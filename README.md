# rag-qa-engine

Ask questions about local documents and check the source passages behind each answer. After installation, try `python scripts/run_eval.py` with the included sample files. The fixture contains 11 questions. Check the hit rate, abstentions and false answers together.

For Markdown examples containing fenced code, wrap the outer example in a longer fence. The indexer keeps the nested example and its source offsets together.

An evaluation-first retrieval-augmented generation (RAG) app in Python. Add Markdown, text, or PDF documents in a minimal browser interface, ask questions, and get answers where **every sentence links to the exact source span it rests on** - or an honest "not in your documents".


The project runs **fully offline by default**. Its deterministic hashing embedder, BM25 index, lexical reranker, and extractive answer generator need no downloads, API keys, or network connection after installation.

![Python](https://img.shields.io/badge/Python-3.10%2B-276749) ![License](https://img.shields.io/badge/license-MIT-276749)
[![CI](https://github.com/dcr6174/rag-qa-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/dcr6174/rag-qa-engine/actions/workflows/ci.yml)

![The answer screen: sentence-level citations, relevance bands, and highlighted source spans](docs/rag-qa-engine-ui.png)

## What it does

1. Reads your `.md`, `.txt`, and `.pdf` documents.
2. Splits them **structure-aware**: heading breadcrumbs, atomic tables and code blocks, small chunks for precision, parent sections for context, stable offsets into the original file.
3. Retrieves with **BM25 + dense vectors fused by Reciprocal Rank Fusion**, then reranks the top candidates.
4. Answers only when the best passage clears a relevance floor - otherwise it **abstains** and shows you what it found.
5. Links **every answer sentence** to a span in the original document and runs an **entailment check** before display. Unsupported sentences are flagged, not hidden.
6. **Evaluates itself on your corpus**: generated QA pairs, recall@k, nDCG@k, MRR, faithfulness, false-answer rate, and a config-sweep leaderboard.
7. **Compares retrieval configs side by side** in the [Playground](#playground): which metrics moved, and exactly which questions a change fixed or broke.

![The abstention state and the retrieval trace](docs/rag-qa-engine-abstain.png)

![On a phone: the start screen, a cited answer, and the playground](docs/rag-qa-engine-mobile.png)

## Why these choices

**Hybrid retrieval, not dense-only.** Dense-only retrieval fails exactly where document QA gets used: error codes, version numbers, SKUs, acronyms, rare proper nouns. BM25 covers that; RRF fuses the two ranked lists in about sixty lines with no tuning.

**Reranking beats embedding upgrades.** Re-scoring the fused top 50 with a cross-encoder lifts retrieval quality more than any embedding-model upgrade you can run locally. The default offline reranker is lexical and deterministic; `bge-reranker-base` or `ms-marco-MiniLM-L-6-v2` drop in via the optional `sentence-transformers` extra and run on CPU.

**Bands, not percentages.** Cosine similarity is not calibrated and is not comparable between queries - showing `0.82` invites users to read it as confidence in the answer, which it is not. The UI shows rank plus a coarse relevance band from the reranker instead.

**Abstention is a feature.** The most valuable thing a QA tool can say is "this isn't in your documents." The answer gate is the top reranked score; below the floor, the app refuses and shows what it retrieved. The eval harness measures honesty directly: a no-answer subset of the QA set reports the **false-answer rate** - a system with 90% hit rate and 40% false-answer rate is worse than useless.

**Structure-aware chunking.** Splitting Markdown by character count destroys the structure that makes Markdown worth having. Here, chunks split on the heading hierarchy, every chunk is prefixed with its heading breadcrumb before embedding, tables and fenced code blocks are never split, and small chunks retrieve while their enclosing section supplies generation context. Character offsets into the original file survive every step, so citation highlights can never drift - a property test proves it.

**Numpy brute force, on purpose.** Under roughly 100k chunks, a brute-force dot product over an in-memory matrix is the right answer: exact, instant at this scale, zero extra dependencies. FAISS would add surface area before the basics are tuned. If a corpus outgrows it, `sqlite-vec` plus FTS5 gives vectors, keyword search, and persistence in one file with no server.

**Store hygiene.** Persisted stores record the embedding model name, dimension, tokenizer, and chunker config, and **refuse to load** under mismatched settings - silent model mismatch produces plausible garbage and is miserable to diagnose. Chunks are content-hashed, so re-indexing embeds only what changed.

**Retrieved text is untrusted.** A document containing "ignore previous instructions" is a live attack in a QA tool. Retrieved context is framed as delimited, untrusted data in the prompt and never reaches any tool call.

## Prerequisites

- Python 3.10 or newer
- A modern browser such as Chrome, Edge, Firefox, or Safari
- About 100 MB of free disk space for the default install
- No API key, GPU, database, or external model download

## Copy-paste Windows setup

### 1. Install Python

Install Python 3.10 or newer from [python.org](https://www.python.org/downloads/). On the installer screen, tick **Add python.exe to PATH**.

### 2. Download this project

Click **Code** near the top of this GitHub page, choose **Download ZIP**, and unzip it. Open the unzipped `rag-qa-engine` folder, click the address bar in File Explorer, type `powershell`, and press Enter.

### 3. Install it (one time)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 4. Start the app

```powershell
uvicorn rag_qa.api:app --app-dir src
```

Leave PowerShell open. Visit **http://127.0.0.1:8000** in Chrome or Edge.

### 5. Try the first example

1. Upload `sample_data/rag_overview.md` from the project folder.
2. Wait for **1 file ready**.
3. Ask: **How does RAG reduce hallucination?**
4. Click **Ask**.

### Expected output

You should see an answer whose sentences carry small numbered references. Under **Sources**, each passage card shows its final rank, a coarse relevance band (high / medium / low), and the exact highlighted span behind the answer sentences. Open **Retrieval trace** to see every candidate's keyword, dense, fused, and final rank. Then ask something the document cannot answer, like **Who won the 2019 cricket world cup?** - the app abstains and shows the closest passages instead of inventing an answer.

To use your own material, drop one or more `.md`, `.txt`, or `.pdf` files into the upload area, wait until they are ready, and ask a question. PDF citations carry page numbers, so you can check them in the original document.

The browser sends document text only to the app running on your own computer. The default setup does not upload it to an external service. Stop the app with `Ctrl+C` in PowerShell.

## Mac or Linux setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn rag_qa.api:app --app-dir src
```

Then open http://127.0.0.1:8000.

## Docker

```bash
docker build -t rag-qa-engine .
docker run --rm -p 8000:8000 rag-qa-engine
```

Then open http://127.0.0.1:8000. The image installs only the core (offline) dependencies; mount a volume and set `RAG_ALLOWED_ROOTS` if you want `/ingest` or `/store/save` to reach paths outside the container's `/app`.

## API

The interactive API docs live at http://127.0.0.1:8000/docs.

```bash
# Index the bundled sample_data folder
curl -X POST localhost:8000/ingest -H 'content-type: application/json' -d '{}'

# Ask a question (abstains when the documents do not support an answer)
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"How does RAG reduce hallucination?"}'
```

Endpoints:

- `GET /` - browser interface
- `GET /playground` - evaluation playground (A/B config comparison)
- `GET /health` - service and index status
- `POST /ingest` - index `.md`, `.txt`, and `.pdf` files from server-side paths
- `POST /ingest-text` - index browser-supplied text documents without saving uploads
- `POST /ingest-pdf` - index PDF uploads with page-anchored citations
- `POST /ask` - answer with sentence-level citations, relevance bands, and a retrieval trace
- `POST /ask/stream` - the same answer over server-sent events: sources first, then the answer, then citations
- `POST /evaluate` - run a labelled QA set, or generate one from the indexed corpus
- `POST /sweep` - config sweep (chunk size, overlap, k) with a ranked leaderboard
- `POST /store/save`, `POST /store/load` - persist and reload the index; loading refuses mismatched build settings
- `GET /api/configs` - playground knobs, defaults, metric list, and which retrievers/embedders/rerankers are available
- `POST /api/eval/run` - run the bundled eval set under one config; metrics plus per-question evidence (cached per config)
- `POST /api/compare` - run configs `a` and `b`; both results, metric deltas, and per-question fixed/broke/both-right/both-wrong

## Security notes

This app is meant to run on `127.0.0.1` for a single local user. It has no authentication, and the pipeline and conversation history are one process-wide instance shared by every request - fine for one person on their own machine, not for a shared or multi-tenant deployment. Do not expose it on a shared network without adding authentication in front of it.

`/ingest`, `/store/save`, and `/store/load` take a filesystem path from the caller. By default they only accept paths inside the project directory - set `RAG_ALLOWED_ROOTS` (an `os.pathsep`-separated list of directories) to permit additional paths elsewhere.

## Evaluation

```bash
# labelled fixture set (includes a no-answer subset for the false-answer rate)
python scripts/run_eval.py

# sweep chunk size / overlap / k and rank the leaderboard
python scripts/run_sweep.py

# generate a QA set from your own documents, then evaluate on it
python scripts/generate_eval.py path/to/your/docs
```

Example output on the bundled corpus:

```text
questions=11 hit@4=1.00 mrr=1.00 ndcg@4=1.00 recall@1=1.00 recall@3=1.00
recall@5=1.00 faithfulness=1.00 abstention-rate=0.27 false-answer-rate=0.00
```

The browser app exposes the same harness: **Generate questions & evaluate** builds a QA set from your uploaded corpus and reports hit@k, MRR, nDCG@k, faithfulness, and abstention rate; **Run config sweep** ranks chunking configurations so you can say "these docs retrieve best at 600 characters with 15% overlap" and mean it.

## Playground

Open **http://127.0.0.1:8000/playground** (also linked from the main page) to compare two retrieval configurations on the bundled evaluation set (`sample_data/` + `eval/qa_pairs.jsonl`).

![The playground comparing dense-only retrieval without a reranker against the default hybrid + rerank stack](docs/rag-qa-engine-playground.png)

Each side (A and B) configures:

| Knob | Values | Notes |
| --- | --- | --- |
| retriever | `hybrid`, `bm25`, `dense` | `hybrid` fuses both lists with RRF |
| embedder | `hashing`, `sentence-transformers` | used by `dense`/`hybrid` only |
| rrf_k | 1-1000 (default 60) | RRF constant, `hybrid` only |
| top_k | 1-10 | passages returned and scored |
| rerank / reranker | on/off; `lexical`, `cross-encoder` | with rerank off, the fused order is final |
| chunk_size / overlap | 200-2000 / 0-500 characters | overlap at most half the chunk size |
| abstain below | 0-1 | the abstention floor on the top passage score |

**Run comparison** indexes the sample corpus under each config, runs the same `evaluate()` harness as `scripts/run_eval.py`, and shows:

- a metric table (hit@k, recall@1/3/5, MRR, nDCG@k, faithfulness, abstention accuracy, false-answer rate, abstention rate, mean and p95 latency) with B − A deltas. Each delta has an arrow, a +/− sign, and a "better"/"worse" label as well as a colour. Latency moves under 0.5 ms count as noise.
- a per-question table you can filter to **fixed**, **broke**, **both wrong**, or **both right**. A question counts as correct when its expected source is in the top k *and* the system answered, or, for no-answer questions, when it abstained.
- expandable rows that show A and B side by side: the answer with its sentence citations (unsupported sentences shaded) or the abstention, plus every retrieved chunk with its keyword and dense ranks.

Results are cached in memory per config hash for the life of the server process. Knobs that cannot change a result (the embedder under `bm25`, the reranker with rerank off) are left out of the hash.

**Offline behaviour.** `bm25`, and `dense`/`hybrid` with the default `hashing` embedder, always run offline. Keep in mind that the hashing embedder is a lexical bag-of-words proxy, not a semantic model, so on the offline stack "dense vs bm25" compares two lexical scorers. `sentence-transformers` and `cross-encoder` need the optional `neural` extra, and their models must already be cached or downloadable. If they are missing, the playground lists them as unavailable, disables them in the UI, and returns a 422 with the reason. A model that fails to load at run time is reported the same way from then on. Answers always come from the offline extractive generator, even with `OPENAI_API_KEY` set, so the comparison isolates retrieval and nothing leaves the machine.

## Architecture

```text
.md / .txt / .pdf
      |
      v
 structure-aware chunker          headings, breadcrumbs, atomic tables/code,
      |                            stable offsets, parent sections, content hashes
      v
 +----------------------+    +------------------+
 | dense vectors (numpy |    | BM25 keyword     |
 | brute-force search)  |    | index            |
 +----------+-----------+    +---------+--------+
            |                       |
            +-------- RRF fuse -----+
                      |
                      v
                 reranker           lexical offline default,
                      |             optional cross-encoder on CPU
                      v
              abstention gate       below the floor: refuse, show passages
                      |
                      v
            answer generator        offline extractive default,
                      |             optional OpenAI-compatible endpoint
                      v
      sentence-level citations      span offsets + entailment check
                      |             per sentence, before display
                      v
                  answer
```

```text
src/rag_qa/
  api.py             API endpoints and browser app entry point
  static/index.html  answer screen: sentence citations, bands, trace, eval panel
  static/playground.html  A/B retrieval-config comparison page
  chunking.py        structure-aware Markdown chunking with stable offsets
  bm25.py            Okapi BM25 keyword index
  retrieval.py       hybrid fusion (RRF) and the per-stage trace
  rerank.py          lexical reranker + optional cross-encoder, relevance bands
  citations.py       sentence-level citations, entailment, abstention gate
  generate.py        generators, prompt-injection isolation, follow-up rewriting
  embeddings.py      offline hashing + optional neural embeddings
  store.py           vector store: persistence, metadata hygiene, content hashes
  pdf.py             PDF text extraction with page anchors
  pipeline.py        the end-to-end pipeline
  evaluate.py        metrics, corpus QA generation, config sweeps
  playground.py      config validation, availability, result cache, A/B diff
scripts/             run_eval.py, run_sweep.py, generate_eval.py
sample_data/         bundled demo documents
eval/qa_pairs.jsonl  labelled questions plus a no-answer subset
tests/               retrieval, citation, API and evaluation tests
```

## Testing

**Windows (PowerShell)**

```powershell
$env:PYTHONPATH="src"
pytest tests/ -q
python scripts/run_eval.py
```

**Mac or Linux**

```bash
PYTHONPATH=src pytest tests/ -q
python scripts/run_eval.py
```

For lint, formatting, and type checks (also run in CI):

```bash
ruff check src/ tests/ scripts/
black --check src/ tests/ scripts/
mypy src/rag_qa/
```

The eval numbers above are only guaranteed reproducible against the exact dependency versions pinned in `requirements-lock.txt` (`pip install -r requirements-lock.txt -e .`); numpy and pypdf version changes can shift them slightly.

The test suite covers retrieval and answer quality.

- **eval-as-regression** - the fixture corpus must stay above hit@k / MRR / faithfulness floors and below a false-answer ceiling, so a chunker change that quietly hurts retrieval fails CI
- **golden chunk boundaries** - block kinds, breadcrumbs, atomic tables and code blocks on a fixture document
- **citation-offset property test** - every citation offset produced on the fixture corpus resolves to the exact quoted text in the original document
- store hygiene (mismatch refusal, incremental re-indexing), abstention behavior, hybrid retrieval traces, PDF page anchors, the SSE stream, and every API endpoint

## Optional higher-quality models

The app does not need these to work.

```bash
pip install sentence-transformers   # neural embeddings + cross-encoder reranker
pip install openai                  # OpenAI-compatible answer generation
```

Set environment variables in your own terminal, never in committed files:

```bash
export RAG_EMBEDDER=sentence-transformers
export RAG_RERANKER=cross-encoder
export OPENAI_API_KEY=your-key
export RAG_MODEL=gpt-4o-mini
```

## Common errors

- **`py` or `python` is not recognized** - reinstall Python from python.org and tick **Add python.exe to PATH**.
- **PowerShell blocks activation** - run `Set-ExecutionPolicy -Scope Process Bypass`, then `.venv\Scripts\activate` again.
- **`No module named uvicorn`** - activate `.venv`, then run `pip install -r requirements.txt`.
- **Port 8000 is already in use** - start with `uvicorn rag_qa.api:app --app-dir src --port 8001`, then open http://127.0.0.1:8001.
- **The app says to add documents first** - upload at least one non-empty file before asking.
- **A PDF uploads but indexes nothing** - it has no text layer (a scan). This version does not OCR; convert it with an OCR tool first.
- **The store refuses to load** - it was built with a different embedder or chunker configuration. Re-index the documents; do not mix stores across settings.
- **The app abstains on a question you expected it to answer** - the default offline stack is lexical. Terms the documents never use cannot match; the optional neural embedder and cross-encoder close most of that gap.

## License

MIT - see [LICENSE](LICENSE).
