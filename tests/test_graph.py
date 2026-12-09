from types import SimpleNamespace

import pytest
from conftest import FakeEmbedder, read_jsonl, write_rules, write_sidecar
from neo4j.exceptions import AuthError, ServiceUnavailable

import build_graph
import ingest
import review
from kb.extract import sanitize
from kb.graph import entity_key, label_key, sync_graph
from kb.graph_store import MemoryGraphStore
from kb.label_sources import load_policy
from kb.labels import Sensitivity, from_chroma_metadata
from kb.llm_classify import Proposal
from kb.pipeline import COLLECTION_NAME, doc_id_for, open_client, run_ingest

HR_LABEL = {
    "sensitivity": "confidential", "topics": ["pay", "hr"], "allowed_groups": ["hr_staff", "hr_manager"],
    "owner_unit": "HR", "region": "SG",
}


class FakeExtractor:
    """Reads lines `ENT name|Type` and `REL source|TYPE|target` from the chunk text."""

    def __init__(self):
        self.texts = []

    def extract(self, text):
        self.texts.append(text)
        entities, relationships = [], []
        for line in text.splitlines():
            if line.startswith("ENT "):
                name, entity_type = line[4:].split("|")
                entities.append({"name": name, "type": entity_type})
            elif line.startswith("REL "):
                source, rel_type, target = line[4:].split("|")
                relationships.append({"source": source, "type": rel_type, "target": target})
        return sanitize({"entities": entities, "relationships": relationships})


@pytest.fixture
def env(tmp_path, policy_dir):
    folder = tmp_path / "docs"
    (folder / "public").mkdir(parents=True)
    (folder / "hr").mkdir()
    write_rules(policy_dir, [
        {"match": "public/**", "sensitivity": "public", "topics": ["general"], "allowed_groups": ["all"]},
    ])
    store = MemoryGraphStore()
    extractor = FakeExtractor()
    catalog = load_policy(policy_dir).catalog

    def ingest_files(**kwargs):
        return run_ingest([folder], embedder=FakeEmbedder(), chroma_path=tmp_path / "chroma",
                          policy_dir=policy_dir, quarantine_path=tmp_path / "quarantine.jsonl",
                          review_queue_path=tmp_path / "review_queue.jsonl", **kwargs)

    def collection():
        return open_client(tmp_path / "chroma").get_collection(COLLECTION_NAME)

    def sync(**kwargs):
        ingest_files(**kwargs)
        return sync_graph(collection(), store, extractor, catalog)

    def write(relative, text, label=None):
        path = folder / relative
        path.write_text(text, encoding="utf-8")
        if label:
            write_sidecar(path, label)
        return path

    def views(name):
        return [v for v in store.entities.values() if v["name"].casefold() == name.casefold()]

    return SimpleNamespace(folder=folder, policy_dir=policy_dir, store=store, extractor=extractor, catalog=catalog,
                           sync=sync, ingest=ingest_files, collection=collection, write=write, views=views)


def chunk_ids(path):
    return {f"{doc_id_for(path)}:0:0"}


def test_views_carry_exactly_the_chunk_label(env):
    path = env.write("hr/pay.txt", "ENT Alice Tan|Person\nENT Payroll|Process\nREL Alice Tan|runs|Payroll", HR_LABEL)
    env.sync()

    metadata = env.collection().get(include=["metadatas"])["metadatas"][0]
    label = from_chroma_metadata(metadata, env.catalog)
    [view] = env.views("Alice Tan")
    assert view["source_chunk_ids"] == sorted(chunk_ids(path))
    assert view["entity_key"] == "person:alice tan" and view["type"] == "Person"
    assert {k: view[k] for k in ("sensitivity", "sensitivity_rank", "topics", "allowed_groups", "owner_unit",
                                  "region", "suspect_injection", "label_version", "label_key")} == {
        "sensitivity": "confidential", "sensitivity_rank": 2, "topics": ["hr", "pay"],
        "allowed_groups": ["hr_manager", "hr_staff"], "owner_unit": "HR", "region": "SG",
        "suspect_injection": False, "label_version": metadata["label_version"], "label_key": label_key(label),
    }
    state = env.store.get_state(doc_id_for(path))
    assert state["label_key"] == view["label_key"] and state["chunk_count"] == 1
    assert state["allowed_groups"] == ["hr_manager", "hr_staff"]


def test_same_entity_with_two_labels_yields_two_views(env):
    public = env.write("public/news.txt", "ENT Acme Corp|Organization")
    env.write("hr/salaries.txt", "ENT ACME  corp|organization", HR_LABEL)
    env.sync()

    views = env.views("Acme Corp") + env.views("ACME  corp")
    assert len(views) == 2
    assert {v["entity_key"] for v in views} == {"organization:acme corp"}
    assert len({v["label_key"] for v in views}) == 2
    [public_view] = [v for v in views if v["sensitivity"] == "public"]
    assert set(public_view["source_chunk_ids"]) == chunk_ids(public)
    assert public_view["allowed_groups"] == ["all"] and public_view["owner_unit"] == ""


def test_relationship_label_equals_endpoint_labels(env):
    env.write("public/a.txt", "ENT Bob|Person\nENT Depot|Place\nREL Bob|works at|Depot")
    env.write("hr/b.txt", "ENT Bob|Person\nENT Depot|Place\nREL Bob|works at|Depot", HR_LABEL)
    env.sync()

    assert len(env.store.relationships) == 2
    for rel in env.store.relationships.values():
        assert rel["type"] == "WORKS_AT"
        for end in (env.store.entities[rel["source_view_id"]], env.store.entities[rel["target_view_id"]]):
            assert end["label_key"] == rel["label_key"]
            for key in ("sensitivity", "topics", "allowed_groups", "owner_unit", "region"):
                assert end[key] == rel[key]


def test_resync_is_a_noop(env):
    env.write("public/a.txt", "ENT Bob|Person")
    env.sync()
    calls = len(env.extractor.texts)
    before = {k: dict(v) for k, v in env.store.entities.items()}

    report = env.sync()

    assert (report.extracted, report.unchanged) == (0, 1)
    assert len(env.extractor.texts) == calls
    assert env.store.entities == before


def test_editing_a_doc_reextracts_only_that_doc(env):
    env.write("public/a.txt", "ENT Bob|Person")
    edited = env.write("public/b.txt", "ENT Carol|Person")
    env.sync()
    env.extractor.texts.clear()
    edited.write_text("ENT Dave|Person", encoding="utf-8")

    report = env.sync()

    assert (report.extracted, report.unchanged) == (1, 1)
    assert env.extractor.texts == ["ENT Dave|Person"]
    assert env.views("Carol") == [] and env.views("Dave") and env.views("Bob")


def test_removed_file_keeps_view_shared_with_same_label_doc(env):
    keep = env.write("public/keep.txt", "ENT Acme|Organization")
    gone = env.write("public/gone.txt", "ENT Acme|Organization\nENT Zed|Person\nREL Zed|founded|Acme")
    env.sync()
    [shared] = env.views("Acme")
    assert set(shared["source_chunk_ids"]) == chunk_ids(keep) | chunk_ids(gone)

    gone.unlink()
    report = env.sync()

    assert report.removed == 1
    [shared] = env.views("Acme")
    assert set(shared["source_chunk_ids"]) == chunk_ids(keep)
    assert env.views("Zed") == [] and env.store.relationships == {}
    assert env.store.get_state(doc_id_for(gone)) is None


def test_quarantined_doc_loses_graph_items(env):
    path = env.write("notes.md", "---\nrbic:\n  sensitivity: internal\n  allowed_groups: [all]\n---\nENT Eve|Person\n")
    env.sync()
    assert env.views("Eve")

    path.write_text("ENT Eve|Person\n", encoding="utf-8")
    report = env.sync()

    assert report.removed == 1
    assert env.store.entities == {} and env.store.states == {}


def test_doc_with_missing_flag_is_invalid(env):
    path = env.write("public/a.txt", "ENT Mallory|Person")
    env.ingest()
    collection = env.collection()
    stored = collection.get(include=["documents", "metadatas", "embeddings"])
    metadata = {k: v for k, v in stored["metadatas"][0].items() if k != "grp__hr_staff"}
    collection.delete(ids=stored["ids"])
    collection.add(ids=stored["ids"], documents=stored["documents"], metadatas=[metadata],
                   embeddings=stored["embeddings"])

    report = sync_graph(collection, env.store, env.extractor, env.catalog)

    assert report.invalid == 1 and report.extracted == 0
    assert env.extractor.texts == []
    assert env.store.entities == {} and env.store.get_state(doc_id_for(path)) is None


def test_invalid_doc_loses_previous_graph_items(env):
    env.write("public/a.txt", "ENT Mallory|Person")
    env.sync()
    collection = env.collection()
    chunk_id = collection.get()["ids"][0]
    collection.update(ids=[chunk_id], metadatas=[{"sensitivity_rank": 3}])

    report = sync_graph(collection, env.store, env.extractor, env.catalog)

    assert report.invalid == 1
    assert env.store.entities == {} and env.store.states == {}


def test_cypher_like_name_is_stored_verbatim(env):
    name = "x'}) DETACH DELETE n //"
    env.write("public/a.txt", f"ENT {name}|Person\nENT Bob|Person\nREL {name}|knows|Bob")
    env.sync()

    assert [v["name"] for v in env.views(name)] == [name]
    assert entity_key(name, "Person") == "person:" + name.casefold()
    assert len(env.store.relationships) == 1


def test_build_graph_cli(env, monkeypatch):
    project = env.folder.parent / "project"
    data = project / "data"
    data.mkdir()
    (data / "a.txt").write_text("ENT Bob|Person", encoding="utf-8")
    write_rules(project / "policy", [{"folder": "data", "match": "**", "sensitivity": "public",
                                      "allowed_groups": ["all"]}])
    monkeypatch.chdir(project)
    monkeypatch.setattr(build_graph, "load_dotenv", lambda: None)
    monkeypatch.setattr(build_graph, "OllamaExtractor", lambda model: env.extractor)
    monkeypatch.setattr(ingest, "OllamaEmbeddings", lambda model: FakeEmbedder())
    monkeypatch.delenv("NEO4J_URI", raising=False)
    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)

    assert build_graph.main([]) == 1
    assert ingest.main([]) == 0
    assert build_graph.main([]) == 4

    monkeypatch.setenv("NEO4J_PASSWORD", "test-password")
    store = MemoryGraphStore()
    connects = []

    def connect(uri, user, password):
        connects.append((uri, user))
        return store

    monkeypatch.setattr(build_graph.Neo4jGraphStore, "connect", connect)
    assert ingest.main(["--graph"]) == 0
    assert connects == [("bolt://127.0.0.1:7687", "neo4j")]
    assert [v["name"] for v in store.entities.values()] == ["Bob"]

    def unreachable(uri, user, password):
        raise ServiceUnavailable("connection refused")

    monkeypatch.setattr(build_graph.Neo4jGraphStore, "connect", unreachable)
    assert build_graph.main([]) == 4

    def bad_auth(uri, user, password):
        raise AuthError("unauthorized")

    monkeypatch.setattr(build_graph.Neo4jGraphStore, "connect", bad_auth)
    assert build_graph.main([]) == 4

    (project / "policy" / "catalog.yaml").write_text("groups: [", encoding="utf-8")
    assert build_graph.main([]) == 2


class FakeLLM:
    model = "fake-llm"

    def classify(self, text, catalog):
        if "Bonus talks" in text:
            return Proposal(Sensitivity.confidential, frozenset({"pay"}), 0.5, "pay discussion")
        return None


def test_section_label_change_resyncs_the_doc(env, tmp_path):
    path = env.write("public/pay.md", "# Pay\nSalary: S$5,200\nENT Alice|Person\n# Plans\nBonus talks\nENT Bob|Person\n")
    report = env.sync(llm_classify=True, llm=FakeLLM())
    assert report.extracted == 1
    [bob] = env.views("Bob")
    assert bob["sensitivity"] == "public"
    state = env.store.get_state(doc_id_for(path))
    [entry] = read_jsonl(tmp_path / "review_queue.jsonl")
    assert review.main(["--queue", str(tmp_path / "review_queue.jsonl"), "--policy", str(env.policy_dir),
                        "approve", entry["id"]]) == 0

    report = env.sync(llm_classify=True, llm=FakeLLM())

    new_state = env.store.get_state(doc_id_for(path))
    assert report.extracted == 1
    assert {k: new_state[k] for k in ("doc_sha256", "label_version", "chunk_count", "label_key")} == {
        k: state[k] for k in ("doc_sha256", "label_version", "chunk_count", "label_key")}
    assert new_state["chunks_hash"] != state["chunks_hash"]
    [bob] = env.views("Bob")
    assert (bob["sensitivity"], bob["topics"]) == ("confidential", ["general", "pay"])
