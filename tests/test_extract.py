import json
import logging

from kb.extract import Extraction, parse_extraction, sanitize


def test_entity_types_are_validated_and_title_cased():
    result = sanitize({"entities": [
        {"name": "  Alice  ", "type": "person"},
        {"name": "Acme", "type": "Org Unit"},
        {"name": "Thing2", "type": "9lives"},
        {"name": "Ledger", "type": 42},
        {"name": "Long", "type": "x" * 41},
    ], "relationships": []})
    assert result.entities == (
        ("Alice", "Person"), ("Acme", "Thing"), ("Thing2", "Thing"), ("Ledger", "Thing"), ("Long", "Thing"),
    )


def test_names_must_be_1_to_200_chars():
    result = sanitize({"entities": [
        {"name": "   ", "type": "Person"}, {"name": "x" * 201, "type": "Person"},
        {"name": "y" * 200, "type": "Person"}, {"name": None, "type": "Person"}, "junk",
    ], "relationships": []})
    assert result.entities == (("y" * 200, "Person"),)


def test_relationship_types_are_sanitized():
    entities = [{"name": "A", "type": "Person"}, {"name": "B", "type": "Person"}]
    result = sanitize({"entities": entities, "relationships": [
        {"source": "A", "type": "works with", "target": "B"},
        {"source": "A", "type": "", "target": "B"},
        {"source": "A", "type": "x" * 60, "target": "B"},
        {"source": "A", "type": "DELETE n; //", "target": "B"},
    ]})
    assert [r[1] for r in result.relationships] == ["WORKS_WITH", "RELATED_TO", "X" * 40, "DELETE_N____"]


def test_relationships_to_unknown_entities_are_dropped_and_deduped():
    result = sanitize({
        "entities": [{"name": "Alice Tan", "type": "Person"}, {"name": "Acme", "type": "Organization"}],
        "relationships": [
            {"source": "alice  TAN", "type": "WORKS_AT", "target": "acme"},
            {"source": "Alice Tan", "type": "works_at", "target": "Acme"},
            {"source": "Alice Tan", "type": "KNOWS", "target": "Mallory"},
        ],
    })
    assert result.relationships == (("Alice Tan", "WORKS_AT", "Acme"),)


def test_entities_are_deduped_and_capped():
    entities = [{"name": f"E{i}", "type": "Thing"} for i in range(80)] + [{"name": "e0", "type": "thing"}]
    relationships = [{"source": f"E{i}", "type": f"R{j}", "target": f"E{i + 1}"} for i in range(40) for j in range(3)]
    result = sanitize({"entities": [{"name": "E0", "type": "Thing"}] + entities, "relationships": relationships})
    assert len(result.entities) == 50 and result.entities[0] == ("E0", "Thing")
    assert len(set(result.entities)) == 50
    assert len(result.relationships) == 100


def test_malformed_json_yields_empty_extraction_and_warning(caplog):
    with caplog.at_level(logging.WARNING):
        assert parse_extraction("{not json") == Extraction()
        assert parse_extraction(json.dumps(["a", "b"])) == Extraction()
        assert parse_extraction(json.dumps({"entities": "Alice"})) == Extraction()
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 3


def test_valid_json_is_parsed():
    raw = json.dumps({"entities": [{"name": "A", "type": "Person"}], "relationships": []})
    assert parse_extraction(raw) == Extraction((("A", "Person"),), ())
