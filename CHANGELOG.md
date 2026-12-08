# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Evaluation playground at `/playground`: two config panels (A/B), a metric
  table with B − A deltas (arrow, sign, and better/worse label, not just
  colour), and a per-question table filterable by fixed / broke / both wrong /
  both right. Expanding a row shows A's and B's answers, citations, and
  retrieved chunks. Linked from the main page.
- Playground API: `GET /api/configs`, `POST /api/eval/run`, `POST /api/compare`.
  These run the existing `evaluate()` harness on the bundled eval set with a
  private pipeline per config, cache results in memory per config hash, and
  report which embedders/rerankers are unavailable offline.
- Retriever knobs: `HybridRetriever`/`RAGPipeline` accept `mode`
  (`hybrid` | `bm25` | `dense`), `rrf_k`, and a default `rerank` flag. The
  defaults are unchanged.
- `evaluate()` now reports abstention accuracy and mean/p95 per-question
  latency, adds `expected_sources`/`latency_ms` to per-question details, and
  can include each question's retrieved passages and citations
  (`include_evidence=True`).
- 29 new tests (99 total).

### Fixed
- Chunking: chunk text was rebuilt by joining blocks with blank lines, but
  the pieces of a split long paragraph (and overlap seeds) are separated by a
  single space or newline in the source. At some chunk sizes (e.g. 250 or
  300) the chunk text therefore drifted from `document[start:end]`, and
  answering raised a citation-offset assertion. Chunk text is now sliced from
  the original document. Output at the default 600/100 is unchanged.
- With a regular (non-editable) install, as in the Dockerfile, the project
  root resolved into site-packages, so the default `/ingest` path and the
  bundled eval set were not found. It now falls back to the working directory
  (`/app` in the image).

## [0.3.1] - 2026-09-19

### Added
- CI (`.github/workflows/ci.yml`): pytest and the eval regression harness on
  Python 3.10-3.12, plus a separate lint job (ruff, black, mypy).
- Packaging via `pyproject.toml` (editable install, `neural`/`llm`/`dev`
  extras); `requirements.txt` remains for the README's copy-paste setup.
- `requirements-lock.txt`: exact pinned versions for reproducible eval numbers.
- `Dockerfile` and `.dockerignore`; see the README's "Docker" section.
- `CONTRIBUTING.md` and GitHub issue/PR templates.
- ruff, black, and mypy configuration in `pyproject.toml`.

### Changed
- `/ingest`, `/store/save`, and `/store/load` now confine caller-supplied
  paths to the project directory by default (`RAG_ALLOWED_ROOTS` extends
  it); previously any filesystem path was accepted.
- Documented the single-process, single-user design of the API (global
  `pipeline`/`_history` state) in code and in a new README "Security notes"
  section.

### Fixed
- Structure-aware chunking: a fenced code block (` ``` `) was closed early by
  an unrelated fence marker of the other kind (`~~~`) appearing as literal
  text inside it, splitting the block. Closing now matches the exact marker
  that opened the block.
- Removed a dead `extract_pages` import in `pipeline.py`.

## [0.3.0] - 2026-09-17

### Added
- Evaluation-first RAG pipeline: structure-aware Markdown/PDF chunking with
  stable offsets, hybrid BM25 + dense retrieval fused with RRF, reranking,
  threshold-based abstention, and sentence-level citations with an
  entailment check before display.
- Content-hash incremental indexing and store hygiene (persisted stores
  refuse to load under mismatched embedder/chunker settings).
- Evaluation harness: recall@k, nDCG@k, MRR, faithfulness, false-answer
  rate, corpus QA generation, and a config-sweep leaderboard.
- FastAPI service and a minimal browser interface with sentence citations,
  relevance bands, a retrieval trace, and an evaluation panel.
- 67 automated tests, including an eval-as-regression gate and a
  citation-offset property test.
