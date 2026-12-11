import os
import uuid
from pathlib import Path

import pytest
from dotenv import load_dotenv

from kb.graph_store import DEFAULT_USER, Neo4jGraphStore

pytestmark = pytest.mark.skipif(not os.environ.get("NEO4J_TEST_URI"), reason="NEO4J_TEST_URI not set")

NAME = "x'}) DETACH DELETE n //"
LABEL = {
    "label_key": "k1", "sensitivity": "confidential", "sensitivity_rank": 2, "topics": ["hr", "pay"],
    "allowed_groups": ["hr_manager"], "owner_unit": "HR", "region": "", "suspect_injection": False,
    "label_version": "v1",
}


@pytest.fixture
def store():
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    store = Neo4jGraphStore.connect(
        os.environ["NEO4J_TEST_URI"], os.environ.get("NEO4J_USER", DEFAULT_USER), os.environ.get("NEO4J_PASSWORD"),
    )
    yield store
    store.close()


def test_write_remove_state_round_trip(store):
    prefix = "test-" + uuid.uuid4().hex[:12]
    d1, d2 = prefix + "-d1", prefix + "-d2"
    v1, v2, r1 = prefix + "-v1", prefix + "-v2", prefix + "-r1"

    def view(view_id, name, chunk_ids):
        return {"view_id": view_id, "entity_key": "person:" + name.casefold(), "name": name, "type": "Person",
                "source_chunk_ids": chunk_ids, **LABEL}

    def state(doc_id):
        return {"doc_id": doc_id, "doc_sha256": "s", "label_version": "v1", "chunk_count": 1, **LABEL}

    def entity(view_id):
        with store.driver.session() as session:
            record = session.run("MATCH (e:Entity {view_id: $id}) RETURN properties(e) AS e", id=view_id).single()
            return record["e"] if record else None

    def rel_count():
        with store.driver.session() as session:
            return session.run("MATCH ()-[r:RELATED {rel_id: $id}]->() RETURN count(r) AS n", id=r1).single()["n"]

    try:
        store.write_doc(d1, state(d1), [view(v1, NAME, [d1 + ":0:0"]), view(v2, "Bob", [d1 + ":0:0"])], [{
            "rel_id": r1, "source_view_id": v1, "target_view_id": v2, "type": "KNOWS",
            "source_chunk_ids": [d1 + ":0:0"], **LABEL,
        }])
        store.write_doc(d2, state(d2), [view(v2, "bob", [d2 + ":0:0"])], [])

        assert store.get_state(d1)["label_key"] == "k1"
        assert {d1, d2} <= set(store.state_doc_ids())
        node = entity(v1)
        assert node["name"] == NAME and node["topics"] == ["hr", "pay"] and node["region"] == ""
        assert sorted(entity(v2)["source_chunk_ids"]) == [d1 + ":0:0", d2 + ":0:0"]
        assert rel_count() == 1

        store.write_doc(d1, state(d1), [view(v1, NAME, [d1 + ":0:0"])], [])
        assert entity(v1)["source_chunk_ids"] == [d1 + ":0:0"]
        assert entity(v2)["source_chunk_ids"] == [d2 + ":0:0"]
        assert rel_count() == 0

        store.remove_doc(d1)
        assert entity(v1) is None and store.get_state(d1) is None
        assert entity(v2)["source_chunk_ids"] == [d2 + ":0:0"]
    finally:
        store.remove_doc(d1)
        store.remove_doc(d2)
    assert entity(v2) is None and store.get_state(d2) is None
