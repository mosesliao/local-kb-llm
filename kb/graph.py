import hashlib
import json
from dataclasses import dataclass

from kb.extract import normalize_name
from kb.labels import LabelError, from_chroma_metadata, merge_strictest
from kb.pipeline import iter_entries


@dataclass
class GraphReport:
    extracted: int = 0
    unchanged: int = 0
    removed: int = 0
    invalid: int = 0
    entities: int = 0
    relationships: int = 0


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def label_properties(label):
    return {
        "sensitivity": label.sensitivity.name,
        "sensitivity_rank": int(label.sensitivity),
        "topics": sorted(label.topics),
        "allowed_groups": sorted(label.allowed_groups),
        "owner_unit": label.owner_unit or "",
        "region": label.region or "",
    }


def label_key(label):
    return _sha256(json.dumps(label_properties(label), sort_keys=True, separators=(",", ":")))[:16]


def entity_key(name, entity_type):
    return f"{entity_type.lower()}:{normalize_name(name)}"


def view_id_for(entity_key_, label_key_):
    return _sha256(f"{entity_key_}|{label_key_}")[:24]


def rel_id_for(source_view_id, rel_type, target_view_id):
    return _sha256(f"{source_view_id}|{rel_type}|{target_view_id}")[:24]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    label: object
    suspect_injection: bool


@dataclass(frozen=True)
class Doc:
    doc_id: str
    doc_sha256: str
    label_version: str
    source: str
    chunks: tuple
    label: object

    def state(self):
        return {
            "doc_id": self.doc_id,
            "doc_sha256": self.doc_sha256,
            "label_version": self.label_version,
            "chunk_count": len(self.chunks),
            "label_key": label_key(self.label),
            "suspect_injection": any(c.suspect_injection for c in self.chunks),
            **label_properties(self.label),
        }


def _single(metadatas, key):
    values = {m.get(key) for m in metadatas}
    if len(values) != 1 or not isinstance(next(iter(values)), str):
        raise LabelError(f"chunks disagree on or lack '{key}'")
    return values.pop()


def read_doc(collection, doc_id, catalog):
    result = collection.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
    rows = sorted(zip(result["ids"], result["documents"], result["metadatas"]))
    if not rows:
        raise LabelError("no chunks")
    metadatas = [m for _, _, m in rows]
    chunks = []
    for chunk_id, text, metadata in rows:
        flag = metadata.get("suspect_injection")
        if not isinstance(flag, bool):
            raise LabelError(f"{chunk_id}: missing or non-boolean suspect_injection")
        try:
            label = from_chroma_metadata(metadata, catalog)
        except LabelError as e:
            raise LabelError(f"{chunk_id}: {e}") from e
        chunks.append(Chunk(chunk_id, text or "", label, flag))
    return Doc(
        doc_id=doc_id,
        doc_sha256=_single(metadatas, "doc_sha256"),
        label_version=_single(metadatas, "label_version"),
        source=metadatas[0].get("source", ""),
        chunks=tuple(chunks),
        label=merge_strictest([c.label for c in chunks], catalog),
    )


def _item_properties(lk, chunks, catalog, label_version):
    label = merge_strictest([c.label for c in chunks], catalog)
    if label_key(label) != lk:
        raise LabelError(f"merged label {label_key(label)} differs from view label {lk}")
    return {
        "label_key": lk,
        **label_properties(label),
        "suspect_injection": any(c.suspect_injection for c in chunks),
        "label_version": label_version,
    }


def build_items(doc, extractor, catalog):
    views = {}
    relationships = {}
    for chunk in doc.chunks:
        lk = label_key(chunk.label)
        extraction = extractor.extract(chunk.text)
        chunk_views = {}
        for name, entity_type in extraction.entities:
            ek = entity_key(name, entity_type)
            vid = view_id_for(ek, lk)
            view = views.setdefault(vid, {"view_id": vid, "entity_key": ek, "name": name,
                                          "type": entity_type, "label_key": lk, "chunks": []})
            if chunk not in view["chunks"]:
                view["chunks"].append(chunk)
            chunk_views.setdefault(normalize_name(name), vid)
        for source, rel_type, target in extraction.relationships:
            source_vid = chunk_views.get(normalize_name(source))
            target_vid = chunk_views.get(normalize_name(target))
            if source_vid is None or target_vid is None:
                continue
            rid = rel_id_for(source_vid, rel_type, target_vid)
            rel = relationships.setdefault(rid, {"rel_id": rid, "source_view_id": source_vid, "type": rel_type,
                                                 "target_view_id": target_vid, "label_key": lk, "chunks": []})
            if chunk not in rel["chunks"]:
                rel["chunks"].append(chunk)

    def finish(item):
        chunks = item.pop("chunks")
        item["source_chunk_ids"] = [c.chunk_id for c in chunks]
        item.update(_item_properties(item["label_key"], chunks, catalog, doc.label_version))
        return item

    view_list = [finish(v) for v in views.values()]
    rel_list = [finish(r) for r in relationships.values()]
    for rel in rel_list:
        for end in (views[rel["source_view_id"]], views[rel["target_view_id"]]):
            if end["label_key"] != rel["label_key"]:
                raise LabelError(f"relationship {rel['rel_id']} label differs from its endpoint")
    return view_list, rel_list


def _is_unchanged(stored, state):
    return stored is not None and all(
        stored.get(key) == state[key] for key in ("doc_sha256", "label_version", "chunk_count", "label_key")
    )


def sync_graph(collection, store, extractor, catalog):
    report = GraphReport()
    doc_ids = sorted({m["doc_id"] for _, m in iter_entries(collection) if m and isinstance(m.get("doc_id"), str)})
    for doc_id in doc_ids:
        try:
            doc = read_doc(collection, doc_id, catalog)
            state = doc.state()
            if _is_unchanged(store.get_state(doc_id), state):
                report.unchanged += 1
                continue
            views, relationships = build_items(doc, extractor, catalog)
        except LabelError as e:
            print(f"Invalid (graph items removed): doc {doc_id}: {e}")
            store.remove_doc(doc_id)
            report.invalid += 1
            continue
        store.write_doc(doc_id, state, views, relationships)
        print(f"Graph: {doc.source or doc_id} ({len(doc.chunks)} chunks, "
              f"{len(views)} entities, {len(relationships)} relationships)")
        report.extracted += 1
        report.entities += len(views)
        report.relationships += len(relationships)

    for doc_id in sorted(set(store.state_doc_ids()) - set(doc_ids)):
        print(f"Removed from graph (no longer indexed): doc {doc_id}")
        store.remove_doc(doc_id)
        report.removed += 1
    return report
