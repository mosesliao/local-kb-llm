from typing import Protocol

from neo4j import GraphDatabase

DEFAULT_URI = "bolt://127.0.0.1:7687"
DEFAULT_USER = "neo4j"

ITEM_KEYS = ("view_id", "rel_id", "source_view_id", "target_view_id", "source_chunk_ids", "name", "suspect_injection")

SCHEMA_QUERIES = (
    "CREATE CONSTRAINT entity_view_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.view_id IS UNIQUE",
    "CREATE CONSTRAINT ingest_state_doc_id IF NOT EXISTS FOR (s:IngestState) REQUIRE s.doc_id IS UNIQUE",
    "CREATE INDEX related_rel_id IF NOT EXISTS FOR ()-[r:RELATED]-() ON (r.rel_id)",
)

GET_STATE = "MATCH (s:IngestState {doc_id: $doc_id}) RETURN properties(s) AS state"

STATE_DOC_IDS = "MATCH (s:IngestState) RETURN s.doc_id AS doc_id"

REMOVE_RELATIONSHIPS = """
MATCH ()-[r:RELATED]->()
WHERE any(c IN r.source_chunk_ids WHERE c STARTS WITH $prefix)
SET r.source_chunk_ids = [c IN r.source_chunk_ids WHERE NOT c STARTS WITH $prefix]
WITH r WHERE size(r.source_chunk_ids) = 0
DELETE r
"""

REMOVE_ENTITIES = """
MATCH (e:Entity)
WHERE any(c IN e.source_chunk_ids WHERE c STARTS WITH $prefix)
SET e.source_chunk_ids = [c IN e.source_chunk_ids WHERE NOT c STARTS WITH $prefix]
WITH e WHERE size(e.source_chunk_ids) = 0
DETACH DELETE e
"""

REMOVE_STATE = "MATCH (s:IngestState {doc_id: $doc_id}) DELETE s"

WRITE_STATE = "CREATE (s:IngestState) SET s = $state"

WRITE_VIEWS = """
UNWIND $views AS v
MERGE (e:Entity {view_id: v.view_id})
ON CREATE SET e.name = v.name, e.source_chunk_ids = [], e.suspect_injection = false
SET e += v.properties,
    e.suspect_injection = e.suspect_injection OR v.suspect_injection,
    e.source_chunk_ids = e.source_chunk_ids + [c IN v.source_chunk_ids WHERE NOT c IN e.source_chunk_ids]
"""

WRITE_RELATIONSHIPS = """
UNWIND $relationships AS r
MATCH (a:Entity {view_id: r.source_view_id}), (b:Entity {view_id: r.target_view_id})
MERGE (a)-[x:RELATED {rel_id: r.rel_id}]->(b)
ON CREATE SET x.source_chunk_ids = [], x.suspect_injection = false
SET x += r.properties,
    x.suspect_injection = x.suspect_injection OR r.suspect_injection,
    x.source_chunk_ids = x.source_chunk_ids + [c IN r.source_chunk_ids WHERE NOT c IN x.source_chunk_ids]
"""


class GraphStore(Protocol):
    def get_state(self, doc_id): ...

    def state_doc_ids(self): ...

    def remove_doc(self, doc_id): ...

    def write_doc(self, doc_id, state, views, relationships): ...

    def close(self): ...


def _chunk_prefix(doc_id):
    return doc_id + ":"


def _split(item):
    return {
        **{k: item[k] for k in ITEM_KEYS if k in item},
        "properties": {k: v for k, v in item.items() if k not in ITEM_KEYS},
    }


class MemoryGraphStore:
    def __init__(self):
        self.entities = {}
        self.relationships = {}
        self.states = {}

    def get_state(self, doc_id):
        state = self.states.get(doc_id)
        return dict(state) if state is not None else None

    def state_doc_ids(self):
        return list(self.states)

    def remove_doc(self, doc_id):
        prefix = _chunk_prefix(doc_id)
        for items in (self.relationships, self.entities):
            for key in list(items):
                item = items[key]
                item["source_chunk_ids"] = [c for c in item["source_chunk_ids"] if not c.startswith(prefix)]
                if not item["source_chunk_ids"]:
                    del items[key]
        self.relationships = {
            k: r for k, r in self.relationships.items()
            if r["source_view_id"] in self.entities and r["target_view_id"] in self.entities
        }
        self.states.pop(doc_id, None)

    def write_doc(self, doc_id, state, views, relationships):
        self.remove_doc(doc_id)
        self.states[doc_id] = dict(state)
        for view in views:
            self._merge(self.entities, view["view_id"], view)
        for rel in relationships:
            if rel["source_view_id"] in self.entities and rel["target_view_id"] in self.entities:
                self._merge(self.relationships, rel["rel_id"], rel)

    @staticmethod
    def _merge(items, key, new):
        existing = items.get(key)
        if existing is None:
            items[key] = {**new, "source_chunk_ids": list(new["source_chunk_ids"])}
            return
        chunk_ids = existing["source_chunk_ids"] + [
            c for c in new["source_chunk_ids"] if c not in existing["source_chunk_ids"]
        ]
        suspect = existing["suspect_injection"] or new["suspect_injection"]
        existing.update({k: v for k, v in new.items() if k != "name"})
        existing["source_chunk_ids"] = chunk_ids
        existing["suspect_injection"] = suspect

    def close(self):
        pass


def _read_state(tx, doc_id):
    record = tx.run(GET_STATE, {"doc_id": doc_id}).single()
    return record["state"] if record else None


def _read_state_doc_ids(tx):
    return [record["doc_id"] for record in tx.run(STATE_DOC_IDS)]


def _remove(tx, doc_id):
    tx.run(REMOVE_RELATIONSHIPS, {"prefix": _chunk_prefix(doc_id)}).consume()
    tx.run(REMOVE_ENTITIES, {"prefix": _chunk_prefix(doc_id)}).consume()
    tx.run(REMOVE_STATE, {"doc_id": doc_id}).consume()


def _write(tx, doc_id, state, views, relationships):
    _remove(tx, doc_id)
    tx.run(WRITE_STATE, {"state": state}).consume()
    tx.run(WRITE_VIEWS, {"views": [_split(v) for v in views]}).consume()
    tx.run(WRITE_RELATIONSHIPS, {"relationships": [_split(r) for r in relationships]}).consume()


class Neo4jGraphStore:
    def __init__(self, driver, database=None):
        self.driver = driver
        self.database = database
        for query in SCHEMA_QUERIES:
            driver.execute_query(query, database_=database)

    @classmethod
    def connect(cls, uri=DEFAULT_URI, user=DEFAULT_USER, password=None, database=None):
        driver = GraphDatabase.driver(uri, auth=(user, password))
        try:
            driver.verify_connectivity()
            return cls(driver, database)
        except Exception:
            driver.close()
            raise

    def _session(self):
        return self.driver.session(database=self.database)

    def get_state(self, doc_id):
        with self._session() as session:
            return session.execute_read(_read_state, doc_id)

    def state_doc_ids(self):
        with self._session() as session:
            return session.execute_read(_read_state_doc_ids)

    def remove_doc(self, doc_id):
        with self._session() as session:
            session.execute_write(_remove, doc_id)

    def write_doc(self, doc_id, state, views, relationships):
        with self._session() as session:
            session.execute_write(_write, doc_id, state, views, relationships)

    def close(self):
        self.driver.close()
