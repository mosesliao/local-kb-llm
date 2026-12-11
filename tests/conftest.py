import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml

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
    (target / "labels.yaml").write_text("version: 1\nrules: []\n", encoding="utf-8")
    return target


def write_rules(policy_dir, rules):
    (policy_dir / "labels.yaml").write_text(yaml.safe_dump({"version": 1, "rules": rules}), encoding="utf-8")


def write_sidecar(path, label):
    Path(str(path) + ".rbic.json").write_text(json.dumps(label), encoding="utf-8")
