import json
from types import SimpleNamespace

import pytest
from conftest import FakeEmbedder, write_rules, write_sidecar

import ingest
from kb.labels import PolicyError
from kb.pipeline import COLLECTION_NAME, LegacyCollectionError, doc_id_for, open_client, run_ingest

LONG_TEXT = "\n\n".join(f"Paragraph {n}. " + "lorem ipsum dolor sit amet " * 20 for n in range(6))


@pytest.fixture
def env(tmp_path, policy_dir):
    folder = tmp_path / "docs"
    folder.mkdir()
    write_rules(policy_dir, [
        {"match": "public/**", "sensitivity": "public", "topics": ["general"], "allowed_groups": ["all"]},
    ])
    (folder / "public").mkdir()

    def run(**kwargs):
        return run_ingest(
            [folder], embedder=FakeEmbedder(), chroma_path=tmp_path / "chroma",
            policy_dir=policy_dir, quarantine_path=tmp_path / "quarantine.jsonl", **kwargs,
        )

    def stored(path=None):
        collection = open_client(tmp_path / "chroma").get_collection(COLLECTION_NAME)
        where = {"doc_id": doc_id_for(path)} if path else None
        return collection.get(where=where, include=["metadatas", "documents"])

    def quarantine():
        lines = (tmp_path / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    return SimpleNamespace(folder=folder, tmp=tmp_path, policy_dir=policy_dir,
                           run=run, stored=stored, quarantine=quarantine)


def test_unlabelled_file_is_quarantined_not_indexed(env):
    labelled = env.folder / "public" / "a.txt"
    labelled.write_text(LONG_TEXT, encoding="utf-8")
    unlabelled = env.folder / "secret.txt"
    unlabelled.write_text("salary list", encoding="utf-8")

    report = env.run()

    assert (report.indexed, report.quarantined) == (1, 1)
    assert env.stored(unlabelled)["ids"] == []
    assert len(env.stored(labelled)["ids"]) > 1
    records = env.quarantine()
    assert [r["path"] for r in records] == [str(unlabelled.resolve())]
    assert "no label" in records[0]["reason"] and records[0]["ts"]


def test_chunk_ids_and_metadata(env):
    path = env.folder / "public" / "a.txt"
    path.write_text(LONG_TEXT, encoding="utf-8")
    env.run()
    result = env.stored(path)
    doc_id = doc_id_for(path)
    assert sorted(result["ids"]) == sorted(f"{doc_id}:0:{i}" for i in range(len(result["ids"])))
    metadata = result["metadatas"][0]
    assert metadata["doc_id"] == doc_id and metadata["grp__all"] is True and metadata["grp__hr_staff"] is False
    assert metadata["chunk_id"] in result["ids"]


def test_unknown_topic_in_sidecar_is_quarantined(env):
    path = env.folder / "public" / "a.txt"
    path.write_text("text", encoding="utf-8")
    write_sidecar(path, {"topics": ["gossip"]})
    report = env.run()
    assert report.quarantined == 1
    assert "unknown topics" in env.quarantine()[0]["reason"]


def test_reingest_is_idempotent(env):
    path = env.folder / "public" / "a.txt"
    path.write_text(LONG_TEXT, encoding="utf-8")
    env.run()
    first = sorted(env.stored()["ids"])

    report = env.run()

    assert (report.indexed, report.unchanged) == (0, 1)
    assert sorted(env.stored()["ids"]) == first
    assert env.quarantine() == []


def test_editing_a_file_replaces_its_chunks(env):
    path = env.folder / "public" / "a.txt"
    path.write_text(LONG_TEXT, encoding="utf-8")
    env.run()
    path.write_text("short replacement", encoding="utf-8")

    report = env.run()

    assert report.indexed == 1
    result = env.stored()
    assert result["documents"] == ["short replacement"]
    assert result["ids"] == [f"{doc_id_for(path)}:0:0"]


def test_label_change_via_sidecar_reindexes(env):
    path = env.folder / "public" / "a.txt"
    path.write_text("text", encoding="utf-8")
    env.run()
    write_sidecar(path, {"sensitivity": "confidential", "allowed_groups": ["hr_manager"]})

    report = env.run()

    assert report.indexed == 1
    assert env.stored(path)["metadatas"][0]["sensitivity"] == "confidential"


def test_removing_a_label_removes_its_chunks(env):
    path = env.folder / "notes.md"
    path.write_text("---\nrbic:\n  sensitivity: internal\n  allowed_groups: [all]\n---\nbody\n", encoding="utf-8")
    env.run()
    assert env.stored(path)["ids"]
    path.write_text("body without label\n", encoding="utf-8")

    report = env.run()

    assert (report.quarantined, report.removed) == (1, 1)
    assert env.stored(path)["ids"] == []


def test_malformed_policy_aborts_with_nothing_written(env):
    (env.folder / "public" / "a.txt").write_text("text", encoding="utf-8")
    (env.policy_dir / "labels.yaml").write_text("version: 1\nrules: [\n", encoding="utf-8")
    with pytest.raises(PolicyError):
        env.run()
    assert not (env.tmp / "chroma").exists()
    assert not (env.tmp / "quarantine.jsonl").exists()


def make_legacy_collection(chroma_path):
    collection = open_client(chroma_path).get_or_create_collection(COLLECTION_NAME)
    collection.add(ids=["chunk-0"], documents=["old"], embeddings=[[0.0] * 8], metadatas=[{"source": "old.pdf"}])


def test_legacy_collection_requires_rebuild(env):
    path = env.folder / "public" / "a.txt"
    path.write_text("text", encoding="utf-8")
    make_legacy_collection(env.tmp / "chroma")

    with pytest.raises(LegacyCollectionError):
        env.run()
    assert env.stored()["ids"] == ["chunk-0"]

    report = env.run(rebuild=True)

    assert report.indexed == 1
    assert env.stored()["ids"] == [f"{doc_id_for(path)}:0:0"]


def test_cli_exit_codes(env, monkeypatch):
    project = env.policy_dir.parent
    data = project / "data"
    data.mkdir()
    (data / "a.txt").write_text("text", encoding="utf-8")
    write_rules(env.policy_dir, [{"folder": "data", "match": "**", "sensitivity": "public", "allowed_groups": ["all"]}])
    monkeypatch.chdir(project)
    monkeypatch.setattr(ingest, "OllamaEmbeddings", lambda model: FakeEmbedder())
    make_legacy_collection(project / "chroma")

    assert ingest.main([]) == 3
    assert ingest.main(["--rebuild"]) == 0
    assert ingest.main([]) == 0
    (env.policy_dir / "catalog.yaml").write_text("groups: [", encoding="utf-8")
    assert ingest.main([]) == 2


def test_deleted_file_chunks_are_removed(env):
    keep = env.folder / "public" / "keep.txt"
    gone = env.folder / "public" / "gone.txt"
    keep.write_text(LONG_TEXT, encoding="utf-8")
    gone.write_text(LONG_TEXT, encoding="utf-8")
    env.run()
    assert env.stored(gone)["ids"]

    gone.unlink()
    report = env.run()

    assert report.removed == 1
    assert env.stored(gone)["ids"] == []
    assert env.stored(keep)["ids"]
