import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from kb.pipeline import COLLECTION_NAME, doc_id_for, open_client, run_ingest

POLICY_DIR = Path(__file__).resolve().parent.parent / "policy"


class FakeEmbedder:
    dimensions = 8

    def _vector(self, text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255 for b in digest[:self.dimensions]]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def policy_dir(tmp_path):
    target = tmp_path / "project" / "policy"
    target.mkdir(parents=True)
    shutil.copy(POLICY_DIR / "catalog.yaml", target)
    shutil.copy(POLICY_DIR / "group_map.json", target)
    shutil.copy(POLICY_DIR / "classifier.yaml", target)
    (target / "labels.yaml").write_text("version: 1\nrules: []\n", encoding="utf-8")
    return target


def write_rules(policy_dir, rules):
    (policy_dir / "labels.yaml").write_text(yaml.safe_dump({"version": 1, "rules": rules}), encoding="utf-8")


def write_sidecar(path, label):
    Path(str(path) + ".rbic.json").write_text(json.dumps(label), encoding="utf-8")


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def ingest_env(tmp_path, policy_dir):
    folder = tmp_path / "docs"
    (folder / "public").mkdir(parents=True)
    write_rules(policy_dir, [
        {"match": "public/**", "sensitivity": "public", "topics": ["general"], "allowed_groups": ["all"]},
    ])

    def run(**kwargs):
        return run_ingest(
            [folder], embedder=FakeEmbedder(), chroma_path=tmp_path / "chroma", policy_dir=policy_dir,
            quarantine_path=tmp_path / "quarantine.jsonl", review_queue_path=tmp_path / "review_queue.jsonl",
            **kwargs,
        )

    def stored(path=None):
        collection = open_client(tmp_path / "chroma").get_collection(COLLECTION_NAME)
        where = {"doc_id": doc_id_for(path)} if path else None
        return collection.get(where=where, include=["metadatas", "documents"])

    return SimpleNamespace(
        folder=folder, tmp=tmp_path, policy_dir=policy_dir, run=run, stored=stored,
        quarantine=lambda: read_jsonl(tmp_path / "quarantine.jsonl"),
        queue=lambda: read_jsonl(tmp_path / "review_queue.jsonl"),
        queue_path=tmp_path / "review_queue.jsonl",
    )
