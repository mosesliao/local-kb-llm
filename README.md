# Your own PC Knowledge 📖 based LLM

## Overview

Ever tried to find that one important document buried in your Computer? 😵‍💫 You know, the one with the exact solution you need, hiding somewhere in your 47 different folders, 12 Google Drives, and that USB stick from 2019.

This application runs a fully local Retrieval‑Augmented Generation (RAG) LLM stack that processes documents, creates vector embeddings, and delivers precise answers on your mess.

- Ollama runs the model 🤖
- ChromaDB stores your knowledge 💾
- Chainlit provides the UI 💬
- LangChain glues everything together 🔗

And nope, no API to Antropic or OpenAI at all.

## Setup

- ✅ Ensure you have Python 3.10+ installed.
- 🐙 Ensure you have [Ollama](https://ollama.com/download) installed and pull the `llama3` model:

```bash
ollama pull llama3
```

- Git clone this repository:

```bash
git clone git@github.com:mosesliao/local-kb-llm.git
```

- (Optional) Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

- Install dependencies (add any missing packages to `requirements.txt` first):

```bash
pip install -r requirements.txt
```

- (Optional, needed for scanned PDFs and images) Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki). On Windows: `winget install UB-Mannheim.TesseractOCR`. The ingest finds it on PATH or in `C:\Program Files\Tesseract-OCR`; otherwise set `TESSERACT_CMD` to the full path of `tesseract.exe`. PDF pages without a text layer, and `.png`/`.jpg` files, are OCR'd. Without Tesseract those files are quarantined, not indexed.

- Place all the PDF files you want to ingest into the `data` folder.

- Ingest PDFs into Chroma:

```bash
python ingest.py
```

- (Optional) You can ingest documents outside the root folder of this application (example):

```bash
python ingest.py -f C:\Users\<yourname>\iCloudDrive\Documents
```

- Run the app (example):

```bash
chainlit run app.py -w
```

## Access labels

Every file needs an access label before it is indexed. The labels are what the rbic-plugin uses to enforce ABAC for its chatbot; this project only writes them. The policy lives in `policy/`:

- `catalog.yaml`: the allowed topics and groups (`all` means everyone).
- `labels.yaml`: rules that label files by path (`match` glob, optional `folder`). The shipped rule labels everything in `data/` as public.
- `group_map.json`: maps directory group names (e.g. "HR Managers") to roles.

A file can also be labelled by Markdown front-matter under an `rbic:` key, or by a sidecar `<file>.rbic.json`. When several sources apply, the strictest label wins. Files with no label or an invalid one are skipped, listed in `quarantine.jsonl`, and any chunks they already had are removed. A malformed policy file aborts the ingest.

### Classification

Documents are split into sections before chunking (Markdown headings, PDF pages; other files are one section), and each section gets its own label. `policy/classifier.yaml` holds regex rules that can only raise a section's label: NRIC/FIN numbers (checksum-validated), salary amounts and bank account numbers make a section confidential and add a topic. Other rules record PII types (email, phone) in each chunk's `pii` field or set `suspect_injection` on chunks with instruction-like text aimed at a model. Matched text is never stored; only rule names show up in `label_reasons`. A malformed `classifier.yaml` aborts the ingest.

An optional Ollama classifier (`llm.enabled` in `classifier.yaml`, or `python ingest.py --llm-classify` for one run) proposes a sensitivity and topics per section. Proposals that would raise the label are applied when their confidence reaches `llm.threshold` and recorded in `policy/reviewed.json`, so later ingests keep the raise even with the LLM off; the rest go to `review_queue.jsonl`:

```bash
python review.py list           # queued proposals and raises the LLM already applied
python review.py show <id>      # prints the section so you can judge it
python review.py approve <id>   # or: reject <id>
python ingest.py                # applies the decisions
```

Decisions are kept in `policy/reviewed.json` and apply until the document's content changes. Rejecting a raise the LLM applied removes it at the next ingest and stops it from coming back; this human reject is the only way a label is ever lowered.

Collections created by older versions hold unlabelled chunks; rebuild once with:

```bash
python ingest.py --rebuild
```

Run the tests with `python -m pytest -q`. See [docs/rbic-labeling-plan.md](docs/rbic-labeling-plan.md) for the full plan.

## Knowledge graph

The labelled chunks can also be turned into a Neo4j knowledge graph whose nodes and relationships carry the same access labels.

- Put `NEO4J_PASSWORD` (and optionally `NEO4J_URI`, default `bolt://127.0.0.1:7687`, and `NEO4J_USER`, default `neo4j`) in `.env`.
- Start Neo4j: `docker compose up -d`.
- After ingesting, build or update the graph with `python build_graph.py` (options `--model`, `--chroma`, `--policy`), or ingest and sync in one go with `python ingest.py --graph`.

An entity that appears under several labels becomes one node ("view") per label, so every node and relationship carries exactly one label; rbic groups the views by `entity_key` at query time. Unchanged documents are skipped on re-runs.

## 🧠 How the RAG Loop Works in This Setup

### Retrieval

ChromaDB performs vector similarity search using embeddings generated by Ollama’s embedding model.

### Generation

Ollama receives a prompt that includes:

- User question
- Retrieved context chunks

### UI

Chainlit handles:

- Chat interface
- Streaming responses
- Session state

## Future todo list

1. Possible features to ingest data from your dropbox or other cloud storage (You can suggest😎)
2. Use other LLM models other than llama3  (You can suggest😎)
