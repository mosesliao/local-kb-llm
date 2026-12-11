# Access labels for vectors and graph (RBIC RAG Phase 2)

- **Date:** 2026-12-09
- **Status:** Steps 0–1 and 3 done; Steps 2, 4–5 not started.
- **Upstream:** rbic-plugin issues #22, #25–#30, #35, #40 (RAG Phase 2, milestone M1
  and the label side of M3).

## Scope

This project **ingests documents and writes access labels**. It produces:

- a Chroma collection where every chunk carries a label, and
- a Neo4j graph where every entity and relationship carries a label.

**rbic-plugin enforces ABAC** on those labels at query time: it compiles each
worker's grants into a vector filter and a graph predicate (rbic #24, #31,
#36, #37) and runs the chatbot. Nothing here decides who sees what at query
time.

Out of scope for this project: retrieval filtering, the chatbot host, user
identity, graph traversal rules, property projection, and query-time leak
tests.

## Rules (do not weaken)

1. **Unlabelled is never indexed.** A file with no label, a malformed label,
   or an unknown topic/group is quarantined, and any chunks it already had are
   removed from the index.
2. **Labels only go up.** When several sources label a file, the strictest
   wins: highest sensitivity, intersection of allowed groups, union of topics.
   Section, PII and classifier findings may raise a label, never lower it.
3. **Fail closed on policy errors.** A malformed `policy/labels.yaml`,
   `policy/catalog.yaml` or `policy/group_map.json` aborts the whole ingest.
4. **No mixing.** Labelled chunks are never written into a collection that
   still holds unlabelled legacy chunks; `--rebuild` is required.
5. **Graph facts inherit the strictest label** of the chunks they came from.
6. **Labels stay current.** A removed file, a lost label or a reclassified
   document updates every chunk, node and edge derived from it.

## Decisions (rbic #21, label side only)

| Question | Decision |
| --- | --- |
| Vector store | Chroma. If rbic settles on pgvector, add a second writer with the same schema. |
| Graph DB | Neo4j Community in local Docker. |
| Entity extraction | `ChatOllama` structured output on local Ollama `llama3`, validated in code (`kb/extract.py`). |
| Group names | Labels use rbic role names; IdP group names are translated through `policy/group_map.json` (rbic format). |

## Label contract (what rbic reads)

Each chunk's metadata in Chroma:

| Field | Type | Used by rbic for |
| --- | --- | --- |
| `chunk_id` | str | `<doc_id>:<section>:<i>`, deterministic |
| `doc_id` | str | first 16 hex chars of sha256 of the resolved path |
| `source` | str | citation |
| `doc_sha256` | str | change detection |
| `sensitivity` | str | `public`, `internal`, `confidential`, `restricted` |
| `sensitivity_rank` | int | 0–3, max-sensitivity grants (`$lte`) |
| `topic__<name>` | bool | topic grants; one per catalogued topic, always written |
| `grp__<name>` | bool | group/role grants; one per catalogued group, always written |
| `topics`, `allowed_groups` | str | comma-joined, display only |
| `owner_unit`, `region` | str | ABAC attribute filters (rbic p2-style, e.g. `region = '{region}'`); empty when unset |
| `pii` | str | comma-joined PII types (Step 2) |
| `suspect_injection` | bool | Step 2 |
| `label_version` | str | hash of the label policy files; cache keys and audit |
| `valid_from` | str | ISO date of ingest |

Chroma metadata values must be scalars, so list fields are stored as one
boolean flag per catalogued value. Every flag is written explicitly, so a
filter never depends on a missing key. The group `all` means every worker.

Graph nodes and relationships (Step 3) carry the same label fields as
properties, with `topics` and `allowed_groups` as lists, plus
`source_chunk_ids`, `label_key`, `suspect_injection` and `label_version`.

## Steps

### Step 0 — Housekeeping (done)
- Deterministic chunk IDs; `upsert`; a document's stale chunks are deleted
  before it is re-written; unchanged files are skipped; files deleted from an
  ingested folder are removed.
- `--rebuild` flag; refuse to write into a collection with legacy `chunk-N`
  entries.
- Logic in the `kb/` package; pinned `requirements.txt`.

### Step 1 — Label sources (done; rbic #22, #25)
- `kb/labels.py`: schema, validation, strictest merge, Chroma metadata
  round trip.
- `kb/label_sources.py`: `policy/labels.yaml` folder rules, Markdown
  front-matter under an `rbic:` key, and `<file>.rbic.json` sidecars, merged
  strictest-wins.
- Quarantine to `quarantine.jsonl`.

### Step 2 — Classify, chunk and scan (rbic #26–#29)
- Section-first chunking: split on Markdown headings and PDF pages, label
  each section, then chunk inside it. No chunk spans two sensitivity levels.
- Rule classifier that only raises labels: NRIC/FIN `[STFGM]\d{7}[A-Z]`,
  salary amounts, bank account numbers.
- Optional Ollama classifier; low-confidence results go to
  `review_queue.jsonl`, approved with a `review.py` CLI.
- Write PII types to `pii` and set `suspect_injection` on instruction-like
  text aimed at a model.

### Step 3 — Labelled graph (done; rbic #35, #40)
- `build_graph.py` (or `ingest.py --graph`) builds the graph from the
  labelled chunks already in Chroma, never by re-reading files. Each chunk's
  label is parsed with `from_chroma_metadata`; if any chunk of a document
  fails, the document is reported as invalid and all its graph items are
  removed.
- Entities and relationships are extracted chunk by chunk with Ollama
  structured output and sanitised in code (entity and relationship types are
  restricted, endpoints must be entities of the same chunk, per-chunk caps).
  The LLM only sees chunk text; labels are attached by code.
- **One view per entity per label.** An entity is identified by
  `entity_key = <type>:<normalised name>`. Chunks are grouped by label
  (`label_key` = 16 hex of sha256 over the canonical label), and each
  (`entity_key`, `label_key`) pair is a separate `:Entity` node, a *view*.
  A relationship joins the two views of its chunk's label, so a relationship
  and both its endpoints always carry the same label. The same entity in a
  public and a confidential document is two views; the public view lists only
  public chunks. rbic groups the views a worker may see by `entity_key` at
  query time. This replaces splitting mixed entities into public and
  restricted-property nodes.
- Every node and relationship carries the label fields (`sensitivity`,
  `sensitivity_rank`, `topics` and `allowed_groups` as lists, `owner_unit`,
  `region` as `""` when unset), `label_key`, `label_version`,
  `suspect_injection` and `source_chunk_ids`. Its label is the strictest
  merge of its source chunks, which by construction equals the view's label;
  a mismatch fails the document. Entity type and relationship type are
  properties (`type`), never Neo4j labels or relationship types; all values
  are passed as Cypher parameters.
- Only `name` and `type` are stored for an entity; no free-form entity
  properties or descriptions are stored in this step.
- `:IngestState {doc_id, doc_sha256, label_version, chunk_count, label_key,
  ...label fields}` records what was extracted per document, so unchanged
  documents are skipped. A changed document has its contributions removed
  (its chunk ids are stripped from every node and relationship; items left
  with none are deleted) and is re-extracted in one transaction. Documents no
  longer in Chroma (removed or quarantined files) lose their graph items.
- If GraphRAG summaries are in scope (rbic #21): label each summary with the
  strictest of its members.

### Step 4 — Lineage and relabel (rbic #30)
- SQLite lineage: document → chunks → nodes/relationships.
- `relabel.py <path>` updates chunk metadata and recomputes the labels of
  every graph item derived from that document; removing a document removes
  its graph items.

### Step 5 — Label verification
- A synthetic HR, finance and public corpus with a canary document per
  sensitivity level.
- Tests: every chunk, node and relationship has a valid label; no chunk spans
  two levels; graph labels equal the strictest of their sources; a relabel or
  removal reaches every derived item.
- A JSON Schema of the label contract that rbic's tests can validate against.
