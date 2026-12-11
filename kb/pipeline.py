import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from kb.chunking import split_sections
from kb.classify import classify
from kb.label_sources import label_for, load_policy
from kb.labels import (
    LabelError,
    PartialLabel,
    from_chroma_metadata,
    label_properties,
    merge_strictest,
    to_chroma_metadata,
)
from kb.llm_classify import OllamaClassifier, safe_reason
from kb.loaders import iter_files, load_file
from kb.review import (
    Decision,
    load_decisions,
    merge_queue,
    now,
    proposal_id,
    read_queue,
    write_decisions,
    write_queue,
)

COLLECTION_NAME = "knowledge_base"
BATCH_SIZE = 64


class LegacyCollectionError(Exception):
    pass


@dataclass
class IngestReport:
    indexed: int = 0
    unchanged: int = 0
    quarantined: int = 0
    removed: int = 0
    queued: int = 0


def doc_id_for(path):
    key = os.path.normcase(str(Path(path).resolve()))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def open_client(chroma_path):
    return chromadb.PersistentClient(path=str(Path(chroma_path).resolve()), settings=Settings(anonymized_telemetry=False))


def iter_entries(collection, page_size=1000):
    offset = 0
    while True:
        page = collection.get(include=["metadatas"], limit=page_size, offset=offset)
        if not page["ids"]:
            return
        yield from zip(page["ids"], page["metadatas"])
        offset += len(page["ids"])


def _has_legacy_entries(collection):
    return any(
        chunk_id.startswith("chunk-") or not metadata or "doc_id" not in metadata
        for chunk_id, metadata in iter_entries(collection)
    )


def open_collection(client, rebuild):
    exists = COLLECTION_NAME in {c.name for c in client.list_collections()}
    if exists and rebuild:
        client.delete_collection(COLLECTION_NAME)
    elif exists and _has_legacy_entries(client.get_collection(COLLECTION_NAME)):
        raise LegacyCollectionError(
            f"Collection '{COLLECTION_NAME}' contains unlabelled legacy chunks. "
            "Re-run with --rebuild to drop and recreate it."
        )
    return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def _is_unchanged(stored_metadatas, doc_sha256, doc_label_hash_, llm_model, catalog):
    if not stored_metadatas:
        return False
    for metadata in stored_metadatas:
        if metadata.get("doc_sha256") != doc_sha256 or metadata.get("doc_label_hash") != doc_label_hash_:
            return False
        if llm_model is not None and metadata.get("llm_model") != llm_model:
            return False
        try:
            from_chroma_metadata(metadata, catalog)
        except LabelError:
            return False
    return True


def doc_label_hash(version, label, approved):
    data = {
        "label_version": version,
        "label": label_properties(label),
        "approved": sorted([d.id, d.section, d.decided_by, d.sensitivity.name, sorted(d.topics)] for d in approved),
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()


def raises(label, sensitivity, topics):
    return sensitivity > label.sensitivity or bool(topics - label.topics)


@dataclass(frozen=True)
class LabelledChunk:
    chunk_id: str
    text: str
    section: int
    title: str
    label: object
    reasons: tuple
    pii: frozenset
    suspect_injection: bool


@dataclass
class DocRun:
    doc_id: str
    doc_sha256: str
    source: str
    file_label: object
    approved: list
    queued: list
    new_decisions: list


class Ingest:
    def __init__(self, collection, policy, embedder, valid_from, decisions=(), llm=None, reviewed_path=None):
        self.collection = collection
        self.policy = policy
        self.classifier = policy.classifier
        self.embedder = embedder
        self.valid_from = valid_from
        self.decisions = list(decisions)
        self.reviewed_path = reviewed_path
        self.llm = llm
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        self.report = IngestReport()
        self.quarantine = []
        self.queued = []

    @property
    def decided_ids(self):
        return {d.id for d in self.decisions}

    def approved_for(self, doc_id, doc_sha256):
        return [d for d in self.decisions
                if d.doc_id == doc_id and d.doc_sha256 == doc_sha256 and d.decision == "approve"]

    def process(self, path, folder):
        doc_id = doc_id_for(path)
        try:
            label = label_for(path, folder, self.policy)
            doc_sha256 = file_sha256(path)
        except (LabelError, OSError) as e:
            self.quarantine_doc(path, doc_id, str(e))
            return
        approved = self.approved_for(doc_id, doc_sha256)
        llm_model = self.llm.model if self.llm else None
        stored = self.collection.get(where={"doc_id": doc_id}, include=["metadatas"])
        if _is_unchanged(stored["metadatas"], doc_sha256, doc_label_hash(self.policy.version, label, approved),
                         llm_model, self.policy.catalog):
            self.report.unchanged += 1
            return
        try:
            sections = split_sections(load_file(path), path)
        except Exception as e:
            self.quarantine_doc(path, doc_id, f"load failed: {e}")
            return
        run = DocRun(doc_id, doc_sha256, str(Path(path).resolve()), label, approved, [], [])
        try:
            chunks = [c for section in sections for c in self.label_section(section, run)]
        except LabelError as e:
            self.quarantine_doc(path, doc_id, str(e))
            return
        if run.new_decisions:
            self.decisions.extend(run.new_decisions)
            write_decisions(self.reviewed_path, self.decisions)
        self.queued.extend(run.queued)
        label_hash = doc_label_hash(self.policy.version, label, self.approved_for(doc_id, doc_sha256))
        self.collection.delete(where={"doc_id": doc_id})
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start:start + BATCH_SIZE]
            metadatas = [
                to_chroma_metadata(
                    c.label, self.policy.catalog,
                    chunk_id=c.chunk_id, doc_id=doc_id, source=run.source, doc_sha256=doc_sha256,
                    label_version=self.policy.version, valid_from=self.valid_from,
                    section=c.section, section_title=c.title, label_reasons=c.reasons,
                    doc_label_hash=label_hash, llm_model=llm_model or "",
                    pii=c.pii, suspect_injection=c.suspect_injection,
                )
                for c in batch
            ]
            texts = [c.text for c in batch]
            self.collection.upsert(
                ids=[c.chunk_id for c in batch], documents=texts, metadatas=metadatas,
                embeddings=self.embedder.embed_documents(texts),
            )
        highest = max((c.label.sensitivity for c in chunks), default=label.sensitivity)
        details = [f"{len(chunks)} chunks", highest.name]
        matched = {(c.section, r[5:]) for c in chunks for r in c.reasons if r.startswith("rule:")}
        rule_sections = Counter(rule for _, rule in matched)
        if rule_sections:
            details.append("rules: " + ", ".join(f"{r}={n}" for r, n in sorted(rule_sections.items())))
        if run.new_decisions:
            details.append(f"raised by llm: {len(run.new_decisions)}")
        if run.queued:
            details.append(f"queued for review: {len(run.queued)}")
        print(f"Indexed: {path} ({'; '.join(details)})")
        self.report.indexed += 1

    def label_section(self, section, run):
        if not section.text.strip():
            return []
        findings = classify(section.text, self.classifier)
        rules = sorted(findings.rules & self.classifier.label_rules)
        decisions = [d for d in run.approved if d.section == section.index]
        partials = [run.file_label.as_partial()]
        if findings.partial is not None:
            partials.append(findings.partial)
        partials.extend(PartialLabel(sensitivity=d.sensitivity, topics=d.topics) for d in decisions)
        try:
            label = merge_strictest(partials, self.policy.catalog)
        except LabelError as e:
            raise LabelError(f"section {section.index}: rules {rules}: {e}") from e
        deciders = {d.decided_by for d in decisions}
        title = self.classifier.redact(section.title)

        if self.llm:
            decision = self.consult_llm(section, run, label, title)
            if decision is not None:
                label = merge_strictest(
                    [label.as_partial(), PartialLabel(sensitivity=decision.sensitivity, topics=decision.topics)],
                    self.policy.catalog,
                )
                deciders.add("llm")
        reasons = ["source", *(f"rule:{r}" for r in rules)]
        reasons += [name for decider, name in (("llm", "llm"), ("human", "review")) if decider in deciders]

        chunks = []
        for i, text in enumerate(self.splitter.split_text(section.text)):
            chunk_findings = classify(text, self.classifier)
            chunks.append(LabelledChunk(
                chunk_id=f"{run.doc_id}:{section.index}:{i}", text=text, section=section.index, title=title, label=label,
                reasons=tuple(reasons), pii=chunk_findings.pii, suspect_injection=chunk_findings.suspect_injection,
            ))
        return chunks

    def consult_llm(self, section, run, label, title):
        proposal = self.llm.classify(section.text, self.policy.catalog)
        if proposal is None or not raises(label, proposal.sensitivity, proposal.topics):
            return None
        entry_id = proposal_id(run.doc_id, run.doc_sha256, section.index, proposal.sensitivity, proposal.topics)
        if entry_id in self.decided_ids:
            return None
        if proposal.confidence < self.classifier.llm.threshold:
            run.queued.append({
                "id": entry_id, "doc_id": run.doc_id, "doc_sha256": run.doc_sha256, "path": run.source,
                "section": section.index, "section_title": title,
                "current": {"sensitivity": label.sensitivity.name, "topics": sorted(label.topics)},
                "proposed": {"sensitivity": proposal.sensitivity.name, "topics": sorted(proposal.topics)},
                "confidence": proposal.confidence,
                "reason": safe_reason(proposal.reason),
                "model": self.llm.model, "ts": now(),
            })
            return None
        decision = Decision(
            id=entry_id, doc_id=run.doc_id, doc_sha256=run.doc_sha256, section=section.index,
            decision="approve", decided_by="llm", confidence=proposal.confidence,
            sensitivity=proposal.sensitivity, topics=proposal.topics, ts=now(),
        )
        run.new_decisions.append(decision)
        return decision

    def quarantine_doc(self, path, doc_id, reason):
        print(f"Quarantined: {path}: {reason}")
        self.quarantine.append({
            "path": str(Path(path).resolve()),
            "reason": reason,
            "ts": now(),
        })
        self.report.quarantined += 1
        if self.collection.get(where={"doc_id": doc_id}, include=[])["ids"]:
            self.collection.delete(where={"doc_id": doc_id})
            self.report.removed += 1


def remove_vanished(collection, folders, seen_doc_ids):
    """Delete chunks of files that lived under an ingested folder but no longer exist there."""
    roots = [os.path.normcase(str(Path(f).resolve())) + os.sep for f in folders]
    vanished = {
        metadata["doc_id"]
        for _, metadata in iter_entries(collection)
        if metadata["doc_id"] not in seen_doc_ids
        and os.path.normcase(metadata.get("source", "")).startswith(tuple(roots))
    }
    for doc_id in vanished:
        print(f"Removed (file no longer present): doc {doc_id}")
        collection.delete(where={"doc_id": doc_id})
    return len(vanished)


def run_ingest(folders, *, embedder, chroma_path="chroma", policy_dir="policy",
               quarantine_path="quarantine.jsonl", review_queue_path="review_queue.jsonl",
               rebuild=False, llm_classify=False, llm=None):
    policy = load_policy(policy_dir)
    reviewed_path = Path(policy_dir) / "reviewed.json"
    decisions = load_decisions(reviewed_path, policy.catalog)
    if llm_classify or policy.classifier.llm.enabled:
        llm = llm or OllamaClassifier(policy.classifier.llm.model)
    else:
        llm = None
    collection = open_collection(open_client(chroma_path), rebuild)
    ingest = Ingest(collection, policy, embedder, date.today().isoformat(), decisions, llm, reviewed_path)
    seen = set()
    for folder in folders:
        for path in iter_files(folder):
            seen.add(doc_id_for(path))
            ingest.process(path, folder)
    ingest.report.removed += remove_vanished(collection, folders, seen)
    with open(quarantine_path, "w", encoding="utf-8") as f:
        for record in ingest.quarantine:
            f.write(json.dumps(record) + "\n")
    live_docs = {m["doc_id"]: m.get("doc_sha256") for _, m in iter_entries(collection)}
    queue = merge_queue(read_queue(review_queue_path) + ingest.queued, live_docs, ingest.decided_ids)
    if queue or Path(review_queue_path).exists():
        write_queue(review_queue_path, queue)
    ingest.report.queued = len(queue)
    return ingest.report
