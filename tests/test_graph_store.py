import ast
import inspect

import kb.graph_store as graph_store
from kb.graph_store import MemoryGraphStore, Neo4jGraphStore

NAME = "x'}) DETACH DELETE n //"
LABEL = {
    "label_key": "k1", "sensitivity": "public", "sensitivity_rank": 0, "topics": ["general"],
    "allowed_groups": ["all"], "owner_unit": "", "region": "", "suspect_injection": False, "label_version": "v1",
}


def view(view_id, name, chunk_ids):
    return {"view_id": view_id, "entity_key": "person:" + name.casefold(), "name": name, "type": "Person",
            "source_chunk_ids": chunk_ids, **LABEL}


def rel(rel_id, source, target, chunk_ids):
    return {"rel_id": rel_id, "source_view_id": source, "target_view_id": target, "type": "KNOWS",
            "source_chunk_ids": chunk_ids, **LABEL}


def state(doc_id):
    return {"doc_id": doc_id, "doc_sha256": "s", "label_version": "v1", "chunk_count": 1, **LABEL}


def test_memory_store_round_trip_keeps_shared_views():
    store = MemoryGraphStore()
    store.write_doc("d1", state("d1"), [view("v1", NAME, ["d1:0:0"]), view("v2", "Bob", ["d1:0:0"])],
                    [rel("r1", "v1", "v2", ["d1:0:0"])])
    store.write_doc("d2", state("d2"), [view("v2", "bob", ["d2:0:0"])], [])

    assert store.entities["v1"]["name"] == NAME
    assert store.entities["v2"]["name"] == "Bob"
    assert store.entities["v2"]["source_chunk_ids"] == ["d1:0:0", "d2:0:0"]
    assert sorted(store.state_doc_ids()) == ["d1", "d2"]

    store.remove_doc("d1")

    assert list(store.entities) == ["v2"] and store.entities["v2"]["source_chunk_ids"] == ["d2:0:0"]
    assert store.relationships == {} and store.get_state("d1") is None


def test_neo4j_store_module_builds_no_cypher_dynamically():
    tree = ast.parse(inspect.getsource(graph_store))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.JoinedStr), f"f-string at line {node.lineno}"
        if isinstance(node, ast.Attribute):
            assert node.attr != "format", f".format at line {node.lineno}"
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
            assert not isinstance(node.left, ast.Constant), f"% formatting at line {node.lineno}"


class FakeResult:
    def consume(self):
        pass

    def single(self):
        return None

    def __iter__(self):
        return iter([])


class FakeTx:
    def __init__(self, calls):
        self.calls = calls

    def run(self, query, parameters=None):
        self.calls.append((query, parameters))
        return FakeResult()


class FakeSession:
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute_write(self, fn, *args):
        self.calls.append("BEGIN")
        return fn(FakeTx(self.calls), *args)

    execute_read = execute_write


class FakeDriver:
    def __init__(self):
        self.calls = []

    def execute_query(self, query, database_=None):
        self.calls.append((query, None))

    def session(self, database=None):
        return FakeSession(self.calls)


def test_neo4j_store_passes_values_only_as_parameters():
    constants = {v for k, v in vars(graph_store).items() if k.isupper() and isinstance(v, str)}
    constants |= set(graph_store.SCHEMA_QUERIES)
    driver = FakeDriver()
    store = Neo4jGraphStore(driver)
    store.write_doc("d1", state("d1"), [view("v1", NAME, ["d1:0:0"])], [])

    queries = [c for c in driver.calls if c != "BEGIN"]
    assert driver.calls.count("BEGIN") == 1
    assert all(query in constants for query, _ in queries)
    assert not any(NAME in query for query, _ in queries)
    [views_param] = [params["views"] for _, params in queries if params and "views" in params]
    assert views_param[0]["name"] == NAME
    assert views_param[0]["properties"]["entity_key"] == "person:" + NAME.casefold()
    assert "name" not in views_param[0]["properties"]
