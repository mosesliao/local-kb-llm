import hashlib
import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from kb.label_sources import label_for, load_policy
from kb.labels import LabelError, from_chroma_metadata, to_chroma_metadata
from kb.loaders import iter_files, load_file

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


def _is_unchanged(stored_metadatas, doc_sha256, version, label, catalog):
    if not stored_metadatas:
        return False
    for metadata in stored_metadatas:
        if metadata.get("doc_sha256") != doc_sha256 or metadata.get("label_version") != version:
            return False
        try:
            if from_chroma_metadata(metadata, catalog) != label:
                return False
        except LabelError:
            return False
    return True


def split_into_chunks(documents, splitter):
    counters = {}
    for document in documents:
        section = int(document.metadata.get("page", 0))
        for text in splitter.split_text(document.page_content):
            i = counters.get(section, 0)
            counters[section] = i + 1
            yield section, i, text


class Ingest:
    def __init__(self, collection, policy, embedder, valid_from):
        self.collection = collection
        self.policy = policy
        self.embedder = embedder
        self.valid_from = valid_from
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        self.report = IngestReport()
        self.quarantine = []

    def process(self, path, folder):
        doc_id = doc_id_for(path)
        try:
            label = label_for(path, folder, self.policy)
            doc_sha256 = file_sha256(path)
        except (LabelError, OSError) as e:
            self.quarantine_doc(path, doc_id, str(e))
            return
        stored = self.collection.get(where={"doc_id": doc_id}, include=["metadatas"])
        if _is_unchanged(stored["metadatas"], doc_sha256, self.policy.version, label, self.policy.catalog):
            self.report.unchanged += 1
            return
        try:
            chunks = list(split_into_chunks(load_file(path), self.splitter))
        except Exception as e:
            self.quarantine_doc(path, doc_id, f"load failed: {e}")
            return
        self.collection.delete(where={"doc_id": doc_id})
        source = str(Path(path).resolve())
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start:start + BATCH_SIZE]
            ids = [f"{doc_id}:{section}:{i}" for section, i, _ in batch]
            texts = [text for _, _, text in batch]
            metadatas = [
                to_chroma_metadata(
                    label, self.policy.catalog,
                    chunk_id=chunk_id, doc_id=doc_id, source=source, doc_sha256=doc_sha256,
                    label_version=self.policy.version, valid_from=self.valid_from,
                )
                for chunk_id in ids
            ]
            self.collection.upsert(
                ids=ids, documents=texts, metadatas=metadatas,
                embeddings=self.embedder.embed_documents(texts),
            )
        print(f"Indexed: {path} ({len(chunks)} chunks, {label.sensitivity.name})")
        self.report.indexed += 1

    def quarantine_doc(self, path, doc_id, reason):
        print(f"Quarantined: {path}: {reason}")
        self.quarantine.append({
            "path": str(Path(path).resolve()),
            "reason": reason,
            "ts": datetime.now(timezone.utc).isoformat(),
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
               quarantine_path="quarantine.jsonl", rebuild=False):
    policy = load_policy(policy_dir)
    collection = open_collection(open_client(chroma_path), rebuild)
    ingest = Ingest(collection, policy, embedder, date.today().isoformat())
    seen = set()
    for folder in folders:
        for path in iter_files(folder):
            seen.add(doc_id_for(path))
            ingest.process(path, folder)
    ingest.report.removed += remove_vanished(collection, folders, seen)
    with open(quarantine_path, "w", encoding="utf-8") as f:
        for record in ingest.quarantine:
            f.write(json.dumps(record) + "\n")
    return ingest.report
