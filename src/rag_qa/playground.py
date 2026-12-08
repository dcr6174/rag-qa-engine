"""Evaluation playground: run the eval harness under a chosen retrieval config
and compare two configs question by question.

Everything here reuses the existing pipeline and ``evaluate()`` - the
playground adds config validation, component-availability reporting, an
in-memory result cache keyed by config hash, and the A/B diff. It never
computes a retrieval metric of its own.

Answers are produced by the offline extractive generator regardless of the
``OPENAI_API_KEY`` setting: the playground compares *retrieval* configs, so
the generator is held constant (and nothing leaves the machine).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .citations import ABSTENTION_THRESHOLD
from .evaluate import evaluate, load_qa_pairs
from .generate import OfflineGenerator
from .pipeline import RAGPipeline
from .retrieval import RRF_K

RRF_K_RANGE = (1, 1000)
TOP_K_RANGE = (1, 10)
CHUNK_SIZE_RANGE = (200, 2000)
OVERLAP_RANGE = (0, 500)
CACHE_SIZE = 32

# Display metadata for the metric table. ``higher_is_better`` drives the sign
# of a "better/worse" delta; ``None`` means the metric has no direction.
METRICS: list[dict] = [
    {"key": "hit_at_k", "label": "hit@k", "higher_is_better": True, "kind": "ratio"},
    {"key": "recall_at_1", "label": "recall@1", "higher_is_better": True, "kind": "ratio"},
    {"key": "recall_at_3", "label": "recall@3", "higher_is_better": True, "kind": "ratio"},
    {"key": "recall_at_5", "label": "recall@5", "higher_is_better": True, "kind": "ratio"},
    {"key": "mrr", "label": "MRR", "higher_is_better": True, "kind": "ratio"},
    {"key": "ndcg_at_k", "label": "nDCG@k", "higher_is_better": True, "kind": "ratio"},
    {"key": "faithfulness", "label": "faithfulness", "higher_is_better": True, "kind": "ratio"},
    {"key": "abstention_accuracy", "label": "abstention accuracy", "higher_is_better": True, "kind": "ratio"},
    {"key": "false_answer_rate", "label": "false-answer rate", "higher_is_better": False, "kind": "ratio"},
    {"key": "abstention_rate", "label": "abstention rate", "higher_is_better": None, "kind": "ratio"},
    {"key": "latency_ms_mean", "label": "latency mean (ms)", "higher_is_better": False, "kind": "ms"},
    {"key": "latency_ms_p95", "label": "latency p95 (ms)", "higher_is_better": False, "kind": "ms"},
]


class PlaygroundConfig(BaseModel):
    """One retrieval configuration. Unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    retriever: Literal["hybrid", "bm25", "dense"] = "hybrid"
    embedder: Literal["hashing", "sentence-transformers"] = "hashing"
    rrf_k: int = Field(default=RRF_K, ge=RRF_K_RANGE[0], le=RRF_K_RANGE[1])
    top_k: int = Field(default=4, ge=TOP_K_RANGE[0], le=TOP_K_RANGE[1])
    rerank: bool = True
    reranker: Literal["lexical", "cross-encoder"] = "lexical"
    chunk_size: int = Field(default=600, ge=CHUNK_SIZE_RANGE[0], le=CHUNK_SIZE_RANGE[1])
    overlap: int = Field(default=100, ge=OVERLAP_RANGE[0], le=OVERLAP_RANGE[1])
    abstention_threshold: float = Field(default=ABSTENTION_THRESHOLD, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _overlap_below_half_chunk(self) -> PlaygroundConfig:
        if self.overlap * 2 > self.chunk_size:
            raise ValueError("overlap must be at most half of chunk_size")
        return self

    def canonical(self) -> PlaygroundConfig:
        """Collapse knobs that cannot affect the result, so equal runs share a cache entry.

        BM25-only retrieval never reads a dense vector, so the embedder is
        irrelevant; with reranking off, the reranker choice is irrelevant.
        """
        updates: dict = {}
        if self.retriever == "bm25":
            updates["embedder"] = "hashing"
        if not self.rerank:
            updates["reranker"] = "lexical"
        return self.model_copy(update=updates) if updates else self

    def cache_key(self) -> str:
        payload = json.dumps(self.canonical().model_dump(), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    a: PlaygroundConfig
    b: PlaygroundConfig


class ComponentUnavailable(RuntimeError):
    """A requested embedder/reranker is not installed or failed to load."""


# Components that were importable but failed to load at run time (typically
# a model that would need a download while offline). Reported by /api/configs.
_load_failures: dict[str, str] = {}
_cache: OrderedDict[str, dict] = OrderedDict()
_lock = threading.Lock()


def _has_sentence_transformers() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def availability() -> dict:
    """Which retrievers, embedders, and rerankers can run right now, and why not."""
    st = _has_sentence_transformers()
    missing = "not installed - pip install -e '.[neural]' (and the model must be downloadable or cached)"

    def neural(name: str) -> dict:
        if not st:
            return {"available": False, "reason": missing}
        if name in _load_failures:
            return {"available": False, "reason": _load_failures[name]}
        return {"available": True, "reason": "installed; first use may need a model download"}

    return {
        "retrievers": {
            "bm25": {"available": True, "reason": "keyword index, always offline"},
            "dense": {
                "available": True,
                "reason": "uses the selected embedder; the offline default is the hashing embedder",
            },
            "hybrid": {"available": True, "reason": "BM25 + dense fused with RRF"},
        },
        "embedders": {
            "hashing": {"available": True, "reason": "deterministic, offline (lexical proxy, not semantic)"},
            "sentence-transformers": neural("sentence-transformers"),
        },
        "rerankers": {
            "lexical": {"available": True, "reason": "deterministic, offline"},
            "cross-encoder": neural("cross-encoder"),
        },
    }


def knobs() -> dict:
    """The configurable knobs, their options or ranges, for building the UI."""
    return {
        "retriever": {"options": ["hybrid", "bm25", "dense"]},
        "embedder": {"options": ["hashing", "sentence-transformers"], "applies_to": ["dense", "hybrid"]},
        "rrf_k": {"min": RRF_K_RANGE[0], "max": RRF_K_RANGE[1], "applies_to": ["hybrid"]},
        "top_k": {"min": TOP_K_RANGE[0], "max": TOP_K_RANGE[1]},
        "rerank": {"options": [True, False]},
        "reranker": {"options": ["lexical", "cross-encoder"]},
        "chunk_size": {"min": CHUNK_SIZE_RANGE[0], "max": CHUNK_SIZE_RANGE[1]},
        "overlap": {"min": OVERLAP_RANGE[0], "max": OVERLAP_RANGE[1], "note": "at most chunk_size / 2"},
        "abstention_threshold": {"min": 0.0, "max": 1.0},
    }


def check_available(config: PlaygroundConfig) -> None:
    """Raise ComponentUnavailable if *config* needs a component that cannot run."""
    config = config.canonical()
    avail = availability()
    needed: list[tuple[str, str]] = []
    if config.retriever != "bm25":
        needed.append(("embedders", config.embedder))
    if config.rerank:
        needed.append(("rerankers", config.reranker))
    for group, name in needed:
        info = avail[group][name]
        if not info["available"]:
            raise ComponentUnavailable(f"{name} is unavailable: {info['reason']}")


def is_correct(detail: dict) -> bool:
    """Per-question verdict used by the A/B diff.

    Answerable: the expected source was retrieved in the top k *and* the
    system answered. Unanswerable: the system abstained.
    """
    if detail.get("unanswerable"):
        return bool(detail.get("abstained"))
    return bool(detail.get("hit")) and not detail.get("abstained")


def _build_pipeline(config: PlaygroundConfig) -> RAGPipeline:
    check_available(config)
    try:
        return RAGPipeline(
            embedder_kind=config.embedder,
            reranker_kind=config.reranker,
            generator=OfflineGenerator(),
            chunk_size=config.chunk_size,
            overlap=config.overlap,
            top_k=config.top_k,
            abstention_threshold=config.abstention_threshold,
            retriever_mode=config.retriever,
            rrf_k=config.rrf_k,
            rerank=config.rerank,
        )
    except Exception as exc:  # missing model files offline, broken install, ...
        component = config.reranker if config.rerank and config.reranker != "lexical" else config.embedder
        _load_failures[component] = f"failed to load ({type(exc).__name__}: {exc})"
        raise ComponentUnavailable(f"{component} could not be loaded: {exc}") from exc


def _run_uncached(config: PlaygroundConfig, docs_dir: Path, qa_path: Path) -> dict:
    started = time.perf_counter()
    pipeline = _build_pipeline(config)
    pipeline.ingest_paths([docs_dir])
    report = evaluate(pipeline, load_qa_pairs(qa_path), k=config.top_k, include_evidence=True)
    metrics = {
        "hit_at_k": report.hit_at_k,
        "mrr": report.mrr,
        "ndcg_at_k": report.ndcg_at_k,
        "faithfulness": report.faithfulness,
        "abstention_rate": report.abstention_rate,
        "abstention_accuracy": report.abstention_accuracy,
        "false_answer_rate": report.false_answer_rate,
        "latency_ms_mean": report.latency_ms_mean,
        "latency_ms_p95": report.latency_ms_p95,
        **{f"recall_at_{kk}": v for kk, v in report.recall_at_k.items()},
    }
    metrics = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}
    questions = [{**d, "correct": is_correct(d)} for d in report.details]
    return {
        "config": config.model_dump(),
        "config_hash": config.cache_key(),
        "metrics": metrics,
        "questions": questions,
        "question_count": report.questions,
        "indexed_chunks": len(pipeline.store),
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
    }


def run_config(config: PlaygroundConfig, docs_dir: Path, qa_path: Path) -> dict:
    """Evaluate *config* on the bundled corpus, memoised per config hash."""
    config = config.canonical()
    key = f"{config.cache_key()}:{docs_dir}:{qa_path}"
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return {**_cache[key], "cached": True}
    result = _run_uncached(config, docs_dir, qa_path)
    with _lock:
        _cache[key] = result
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    return {**result, "cached": False}


def clear_cache() -> None:
    with _lock:
        _cache.clear()
        _load_failures.clear()


def metric_deltas(a: dict, b: dict) -> dict:
    """``b - a`` for every metric both runs report as a number (else ``None``)."""
    out: dict = {}
    for key in dict.fromkeys([*a, *b]):
        va, vb = a.get(key), b.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            out[key] = round(vb - va, 4)
        else:
            out[key] = None
    return out


def diff_questions(a_questions: list[dict], b_questions: list[dict]) -> dict:
    """Classify each question as fixed / broke / both_right / both_wrong (A -> B).

    Pure function over per-question detail dicts (``question`` plus the
    fields ``is_correct`` reads). Questions are matched by text; one that only
    one side has is reported as ``missing``.
    """
    b_by_question = {q["question"]: q for q in b_questions}
    counts = {"fixed": 0, "broke": 0, "both_right": 0, "both_wrong": 0, "missing": 0}
    rows: list[dict] = []
    seen: set[str] = set()
    for qa in a_questions:
        text = qa["question"]
        seen.add(text)
        qb = b_by_question.get(text)
        a_ok = is_correct(qa)
        if qb is None:
            status = "missing"
            b_ok = None
        else:
            b_ok = is_correct(qb)
            status = {
                (False, True): "fixed",
                (True, False): "broke",
                (True, True): "both_right",
                (False, False): "both_wrong",
            }[(a_ok, b_ok)]
        counts[status] += 1
        rows.append(
            {
                "question": text,
                "status": status,
                "unanswerable": bool(qa.get("unanswerable")),
                "a_correct": a_ok,
                "b_correct": b_ok,
                "a_rank": qa.get("rank"),
                "b_rank": qb.get("rank") if qb else None,
            }
        )
    for qb in b_questions:
        if qb["question"] not in seen:
            counts["missing"] += 1
            rows.append(
                {
                    "question": qb["question"],
                    "status": "missing",
                    "unanswerable": bool(qb.get("unanswerable")),
                    "a_correct": None,
                    "b_correct": is_correct(qb),
                    "a_rank": None,
                    "b_rank": qb.get("rank"),
                }
            )
    return {"counts": counts, "questions": rows}


def compare(a: PlaygroundConfig, b: PlaygroundConfig, docs_dir: Path, qa_path: Path) -> dict:
    run_a = run_config(a, docs_dir, qa_path)
    run_b = run_config(b, docs_dir, qa_path)
    return {
        "a": run_a,
        "b": run_b,
        "metric_deltas": metric_deltas(run_a["metrics"], run_b["metrics"]),
        "diff": diff_questions(run_a["questions"], run_b["questions"]),
    }


def eval_set_summary(docs_dir: Path, qa_path: Path) -> dict:
    pairs = load_qa_pairs(qa_path)
    unanswerable = sum(1 for p in pairs if p.get("unanswerable"))
    return {
        "questions": len(pairs),
        "answerable": len(pairs) - unanswerable,
        "unanswerable": unanswerable,
        "documents": sorted(
            f.name for f in docs_dir.rglob("*") if f.suffix.lower() in {".md", ".txt", ".pdf"}
        ),
    }
