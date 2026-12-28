import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from kb.labels import PolicyError, Sensitivity

DECISIONS = ("approve", "reject")
DECIDERS = ("human", "llm")
DECISION_KEYS = {
    "id", "doc_id", "doc_sha256", "section", "decision", "decided_by", "confidence", "sensitivity", "topics", "ts",
}


@dataclass(frozen=True)
class Decision:
    id: str
    doc_id: str
    doc_sha256: str
    section: int
    decision: str
    decided_by: str
    confidence: float | None
    sensitivity: Sensitivity
    topics: frozenset
    ts: str

    @property
    def applied_by_llm(self):
        return self.decision == "approve" and self.decided_by == "llm"

    def to_json(self):
        return {
            "id": self.id, "doc_id": self.doc_id, "doc_sha256": self.doc_sha256, "section": self.section,
            "decision": self.decision, "decided_by": self.decided_by, "confidence": self.confidence,
            "sensitivity": self.sensitivity.name, "topics": sorted(self.topics), "ts": self.ts,
        }


def now():
    return datetime.now(timezone.utc).isoformat()


def proposal_id(doc_id, doc_sha256, section, sensitivity, topics):
    key = f"{doc_id}|{doc_sha256}|{section}|{sensitivity.name}:{','.join(sorted(topics))}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _decision(raw, origin, catalog):
    if not isinstance(raw, dict) or set(raw) != DECISION_KEYS:
        raise PolicyError(f"{origin}: needs exactly the keys {sorted(DECISION_KEYS)}")
    if not all(isinstance(raw[k], str) and raw[k] for k in ("id", "doc_id", "doc_sha256", "ts")):
        raise PolicyError(f"{origin}: id, doc_id, doc_sha256 and ts must be non-empty strings")
    if isinstance(raw["section"], bool) or not isinstance(raw["section"], int):
        raise PolicyError(f"{origin}: section must be an integer")
    if raw["decision"] not in DECISIONS:
        raise PolicyError(f"{origin}: decision must be one of {list(DECISIONS)}")
    if raw["decided_by"] not in DECIDERS:
        raise PolicyError(f"{origin}: decided_by must be one of {list(DECIDERS)}")
    confidence = raw["confidence"]
    if raw["decided_by"] == "human" and confidence is not None:
        raise PolicyError(f"{origin}: confidence must be null for a human decision")
    if raw["decided_by"] == "llm" and (
            isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1):
        raise PolicyError(f"{origin}: confidence must be a number between 0 and 1 for an llm decision")
    if raw["sensitivity"] not in Sensitivity.__members__:
        raise PolicyError(f"{origin}: unknown sensitivity {raw['sensitivity']!r}")
    topics = raw["topics"]
    if not isinstance(topics, list) or not all(isinstance(t, str) for t in topics):
        raise PolicyError(f"{origin}: topics must be a list of names")
    unknown = set(topics) - catalog.topics
    if unknown:
        raise PolicyError(f"{origin}: unknown topics {sorted(unknown)}")
    return Decision(raw["id"], raw["doc_id"], raw["doc_sha256"], raw["section"], raw["decision"],
                    raw["decided_by"], confidence, Sensitivity[raw["sensitivity"]], frozenset(topics), raw["ts"])


def load_decisions(path, catalog):
    path = Path(path)
    if not path.exists():
        return ()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise PolicyError(f"{path}: {e}") from e
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("decisions"), list):
        raise PolicyError(f"{path}: expected {{\"version\": 1, \"decisions\": [...]}}")
    return tuple(_decision(raw, f"{path} decision {n}", catalog) for n, raw in enumerate(data["decisions"], start=1))


def _write_atomic(path, text):
    path = Path(path)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(temp, path)
    except BaseException:
        os.unlink(temp)
        raise


def write_decisions(path, decisions):
    data = {"version": 1, "decisions": [d.to_json() for d in decisions]}
    _write_atomic(path, json.dumps(data, indent=2) + "\n")


def read_queue(path):
    path = Path(path)
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            entries.append(entry)
    return entries


def write_queue(path, entries):
    _write_atomic(path, "".join(json.dumps(e) + "\n" for e in entries))


def merge_queue(entries, live_docs, decided_ids):
    merged = {}
    for entry in entries:
        if live_docs.get(entry.get("doc_id")) == entry.get("doc_sha256") and entry["id"] not in decided_ids:
            merged.setdefault(entry["id"], entry)
    return list(merged.values())


def decide(entry_id, decision, queue_path, reviewed_path, catalog):
    queue = read_queue(queue_path)
    decisions = list(load_decisions(reviewed_path, catalog))
    queued = [e for e in queue if e["id"] == entry_id]
    applied = [d for d in decisions if d.id == entry_id and d.applied_by_llm]
    if queued:
        entry = queued[0]
        record = _decision({
            "id": entry["id"], "doc_id": entry["doc_id"], "doc_sha256": entry["doc_sha256"],
            "section": entry["section"], "decision": decision, "decided_by": "human", "confidence": None,
            "sensitivity": entry["proposed"]["sensitivity"], "topics": entry["proposed"]["topics"], "ts": now(),
        }, f"queue entry {entry_id}", catalog)
    elif applied and decision == "reject":
        record = replace(applied[0], decision="reject", decided_by="human", confidence=None, ts=now())
    else:
        raise LookupError(f"no queued proposal {entry_id}" if decision == "approve"
                          else f"no queued proposal or applied llm decision {entry_id}")
    write_decisions(reviewed_path, [*(d for d in decisions if d.id != entry_id), record])
    if queued:
        write_queue(queue_path, [e for e in queue if e["id"] != entry_id])
    return record
