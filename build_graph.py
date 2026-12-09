import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j.exceptions import AuthError, DriverError, Neo4jError

from kb.extract import OllamaExtractor
from kb.graph import sync_graph
from kb.graph_store import DEFAULT_URI, DEFAULT_USER, Neo4jGraphStore
from kb.label_sources import load_policy
from kb.labels import PolicyError
from kb.pipeline import COLLECTION_NAME, open_client


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the labelled Neo4j knowledge graph from the Chroma index")
    parser.add_argument("--model", default="llama3", help="Ollama model used for entity extraction")
    parser.add_argument("--chroma", default="chroma", help="Chroma persistence directory")
    parser.add_argument("--policy", default="policy", help="Label policy directory")
    args = parser.parse_args(argv)
    load_dotenv()

    try:
        policy = load_policy(args.policy)
    except PolicyError as e:
        print(f"Policy error, graph not built: {e}", file=sys.stderr)
        return 2

    client = open_client(args.chroma) if Path(args.chroma).is_dir() else None
    if client is None or COLLECTION_NAME not in {c.name for c in client.list_collections()}:
        print(f"No collection '{COLLECTION_NAME}' in {args.chroma}; run ingest.py first.", file=sys.stderr)
        return 1
    collection = client.get_collection(COLLECTION_NAME)

    uri = os.environ.get("NEO4J_URI", DEFAULT_URI)
    user = os.environ.get("NEO4J_USER", DEFAULT_USER)
    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        print("NEO4J_PASSWORD is not set (add it to .env).", file=sys.stderr)
        return 4
    try:
        store = Neo4jGraphStore.connect(uri, user, password)
    except AuthError:
        print(f"Neo4j authentication failed for user '{user}' at {uri}.", file=sys.stderr)
        return 4
    except (DriverError, Neo4jError) as e:
        print(f"Neo4j is unreachable at {uri} ({type(e).__name__}). Is 'docker compose up -d' running?",
              file=sys.stderr)
        return 4

    try:
        report = sync_graph(collection, store, OllamaExtractor(args.model), policy.catalog)
    finally:
        store.close()
    print(
        f"Graph: extracted {report.extracted}, unchanged {report.unchanged}, removed {report.removed}, "
        f"invalid {report.invalid}; wrote {report.entities} entities, {report.relationships} relationships"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
