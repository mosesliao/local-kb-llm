import argparse
import sys
from pathlib import Path

from kb.chunking import split_sections
from kb.label_sources import load_policy
from kb.labels import PolicyError
from kb.loaders import load_file
from kb.pipeline import file_sha256
from kb.review import decide, load_decisions, read_queue


def _describe(label):
    topics = ",".join(label["topics"]) or "-"
    return f"{label['sensitivity']} [{topics}]"


def _summary(entry):
    return (f"{entry['id']}  {entry['path']}  section {entry['section']} {entry['section_title']!r}: "
            f"{_describe(entry['current'])} -> {_describe(entry['proposed'])} "
            f"(confidence {entry['confidence']:.2f}, {entry['model']})")


def _applied_summary(decision):
    topics = ",".join(sorted(decision.topics)) or "-"
    return (f"{decision.id}  [applied by llm]  doc {decision.doc_id} section {decision.section}: "
            f"raised to {decision.sensitivity.name} [{topics}] (confidence {decision.confidence:.2f}); "
            f"reject to undo")


def show(entry):
    print(_summary(entry))
    print(f"Reason: {entry['reason']}")
    path = Path(entry["path"])
    if not path.exists():
        print("The file no longer exists.")
        return
    if file_sha256(path) != entry["doc_sha256"]:
        print("The file has changed since this proposal was made; run python ingest.py to refresh the queue.")
        return
    for section in split_sections(load_file(path), path):
        if section.index == entry["section"]:
            print("-" * 72)
            print(section.text)
            return
    print("The section no longer exists.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Review label proposals from the LLM classifier")
    parser.add_argument("--queue", default="review_queue.jsonl", help="Review queue file")
    parser.add_argument("--policy", default="policy", help="Label policy directory (holds reviewed.json)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List proposals awaiting review")
    for name in ("show", "approve", "reject"):
        commands.add_parser(name).add_argument("id")
    args = parser.parse_args(argv)

    queue = read_queue(args.queue)
    if args.command == "list":
        try:
            policy = load_policy(args.policy)
            applied = [d for d in load_decisions(Path(args.policy) / "reviewed.json", policy.catalog)
                       if d.applied_by_llm]
        except PolicyError as e:
            print(f"Policy error: {e}", file=sys.stderr)
            return 2
        for entry in queue:
            print(_summary(entry))
        for decision in applied:
            print(_applied_summary(decision))
        if not queue and not applied:
            print("No proposals awaiting review and no applied llm decisions.")
        return 0
    if args.command == "show":
        matches = [e for e in queue if e["id"] == args.id]
        if not matches:
            print(f"No queued proposal {args.id}.", file=sys.stderr)
            return 1
        show(matches[0])
        return 0

    try:
        policy = load_policy(args.policy)
        decide(args.id, "approve" if args.command == "approve" else "reject",
               args.queue, Path(args.policy) / "reviewed.json", policy.catalog)
    except PolicyError as e:
        print(f"Policy error, nothing recorded: {e}", file=sys.stderr)
        return 2
    except LookupError as e:
        print(f"{e}.", file=sys.stderr)
        return 1
    print(f"{'Approved' if args.command == 'approve' else 'Rejected'} {args.id}; run python ingest.py to apply.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
