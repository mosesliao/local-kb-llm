import argparse
import sys

from langchain_ollama import OllamaEmbeddings

import build_graph
from kb.labels import PolicyError
from kb.pipeline import LegacyCollectionError, run_ingest

DATA_DIR = "data"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ingest labelled documents into ChromaDB")
    parser.add_argument("--folders", "-f", nargs="+", help="Folder paths to ingest (defaults to 'data')")
    parser.add_argument("--rebuild", action="store_true", help="Drop and recreate the collection before ingesting")
    parser.add_argument("--graph", action="store_true", help="Sync the Neo4j knowledge graph after ingesting")
    parser.add_argument("--llm-classify", action="store_true",
                        help="Run the Ollama section classifier even if it is off in policy/classifier.yaml")
    args = parser.parse_args(argv)

    folders = args.folders or [DATA_DIR]
    print(f"Ingesting from: {folders}")

    try:
        report = run_ingest(folders, embedder=OllamaEmbeddings(model="nomic-embed-text"), rebuild=args.rebuild,
                            llm_classify=args.llm_classify)
    except PolicyError as e:
        print(f"Policy error, nothing ingested: {e}", file=sys.stderr)
        return 2
    except LegacyCollectionError as e:
        print(e, file=sys.stderr)
        return 3

    print(
        f"Indexed: {report.indexed}, unchanged: {report.unchanged}, "
        f"quarantined: {report.quarantined}, removed: {report.removed}"
    )
    if report.quarantined:
        print("See quarantine.jsonl for quarantined files.")
    if report.queued:
        print(f"{report.queued} label proposals await review: python review.py list")
    if args.graph:
        return build_graph.main([])
    return 0


if __name__ == "__main__":
    sys.exit(main())
