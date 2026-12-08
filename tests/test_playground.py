import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rag_qa import playground
from rag_qa.api import app
from rag_qa.chunking import split_markdown
from rag_qa.playground import PlaygroundConfig, diff_questions, is_correct, metric_deltas

client = TestClient(app)


@pytest.fixture(autouse=True)
def fresh_cache():
    playground.clear_cache()
    yield
    playground.clear_cache()


# ---- config validation ------------------------------------------------------


def test_defaults_match_the_pipeline_defaults():
    config = PlaygroundConfig()
    assert config.retriever == "hybrid"
    assert config.rerank is True
    assert config.rrf_k == 60
    assert (config.chunk_size, config.overlap, config.top_k) == (600, 100, 4)


@pytest.mark.parametrize(
    "fields",
    [
        {"retriever": "splade"},
        {"top_k": 0},
        {"top_k": 11},
        {"rrf_k": 0},
        {"chunk_size": 50},
        {"overlap": -1},
        {"chunk_size": 300, "overlap": 200},  # overlap above half the chunk
        {"abstention_threshold": 1.5},
        {"unknown_knob": True},
    ],
)
def test_invalid_configs_are_rejected(fields):
    with pytest.raises(ValidationError):
        PlaygroundConfig(**fields)


def test_canonical_collapses_irrelevant_knobs_into_one_cache_key():
    a = PlaygroundConfig(retriever="bm25", embedder="sentence-transformers")
    b = PlaygroundConfig(retriever="bm25", embedder="hashing")
    assert a.cache_key() == b.cache_key()
    c = PlaygroundConfig(rerank=False, reranker="cross-encoder")
    d = PlaygroundConfig(rerank=False, reranker="lexical")
    assert c.cache_key() == d.cache_key()
    assert PlaygroundConfig(top_k=3).cache_key() != PlaygroundConfig(top_k=4).cache_key()


def test_unavailable_component_is_reported_not_crashed(monkeypatch):
    monkeypatch.setattr(playground, "_has_sentence_transformers", lambda: False)
    avail = playground.availability()
    assert avail["embedders"]["sentence-transformers"]["available"] is False
    assert avail["retrievers"]["bm25"]["available"] is True
    with pytest.raises(playground.ComponentUnavailable):
        playground.check_available(PlaygroundConfig(embedder="sentence-transformers"))
    # bm25 never reads a dense vector, so it runs regardless of the embedder field
    playground.check_available(PlaygroundConfig(retriever="bm25", embedder="sentence-transformers"))


# ---- diff logic (pure) --------------------------------------------------------


def _q(question, hit=True, abstained=False, rank=1, unanswerable=False):
    if unanswerable:
        return {"question": question, "unanswerable": True, "abstained": abstained}
    return {"question": question, "hit": hit, "abstained": abstained, "rank": rank if hit else None}


def test_is_correct_rules():
    assert is_correct(_q("a"))
    assert not is_correct(_q("a", hit=False))
    assert not is_correct(_q("a", abstained=True))  # retrieved but refused to answer
    assert is_correct(_q("u", unanswerable=True, abstained=True))
    assert not is_correct(_q("u", unanswerable=True, abstained=False))


def test_diff_classifies_fixed_broke_both():
    a = [
        _q("fixed", hit=False),
        _q("broke"),
        _q("right"),
        _q("wrong", hit=False),
        _q("honest", unanswerable=True, abstained=False),
    ]
    b = [
        _q("fixed", rank=2),
        _q("broke", abstained=True),
        _q("right"),
        _q("wrong", hit=False),
        _q("honest", unanswerable=True, abstained=True),
    ]
    diff = diff_questions(a, b)
    assert diff["counts"] == {"fixed": 2, "broke": 1, "both_right": 1, "both_wrong": 1, "missing": 0}
    status = {row["question"]: row["status"] for row in diff["questions"]}
    assert status == {
        "fixed": "fixed",
        "broke": "broke",
        "right": "both_right",
        "wrong": "both_wrong",
        "honest": "fixed",
    }
    fixed = next(r for r in diff["questions"] if r["question"] == "fixed")
    assert (fixed["a_rank"], fixed["b_rank"]) == (None, 2)


def test_diff_reports_questions_only_one_side_has():
    diff = diff_questions([_q("only-a")], [_q("only-b")])
    assert diff["counts"]["missing"] == 2
    assert {r["question"] for r in diff["questions"]} == {"only-a", "only-b"}


def test_metric_deltas_are_b_minus_a_and_skip_missing():
    deltas = metric_deltas({"mrr": 0.5, "far": None, "x": 1}, {"mrr": 0.75, "far": 0.1, "x": 1})
    assert deltas == {"mrr": 0.25, "far": None, "x": 0}


# ---- endpoints -----------------------------------------------------------------


def test_configs_endpoint_lists_knobs_availability_and_eval_set():
    data = client.get("/api/configs").json()
    assert data["defaults"]["retriever"] == "hybrid"
    assert set(data["knobs"]["retriever"]["options"]) == {"bm25", "dense", "hybrid"}
    assert data["availability"]["retrievers"]["bm25"]["available"] is True
    assert data["eval_set"]["questions"] == 11
    assert data["eval_set"]["unanswerable"] == 3
    keys = {m["key"] for m in data["metrics"]}
    assert keys >= {"hit_at_k", "mrr", "abstention_accuracy", "latency_ms_mean"}


def test_eval_run_returns_metrics_and_per_question_evidence():
    response = client.post("/api/eval/run", json={"retriever": "bm25"})
    assert response.status_code == 200
    data = response.json()
    assert data["cached"] is False
    assert data["config"]["retriever"] == "bm25"
    for key in ("hit_at_k", "mrr", "ndcg_at_k", "recall_at_1", "faithfulness", "false_answer_rate"):
        assert key in data["metrics"]
    assert data["metrics"]["latency_ms_mean"] >= 0
    assert len(data["questions"]) == 11
    answered = next(q for q in data["questions"] if not q.get("unanswerable"))
    assert answered["sources"] and "text" in answered["sources"][0]
    assert "correct" in answered and "citations" in answered
    # bm25-only retrieval never ranks a dense list
    assert all(s["dense_rank"] is None for s in answered["sources"])


def test_eval_run_is_cached_per_config():
    first = client.post("/api/eval/run", json={"top_k": 3}).json()
    second = client.post("/api/eval/run", json={"top_k": 3}).json()
    assert first["cached"] is False and second["cached"] is True
    assert first["config_hash"] == second["config_hash"]
    assert first["metrics"] == second["metrics"]


def test_eval_run_validation_and_unavailable_component(monkeypatch):
    assert client.post("/api/eval/run", json={"retriever": "nope"}).status_code == 422
    monkeypatch.setattr(playground, "_has_sentence_transformers", lambda: False)
    response = client.post("/api/eval/run", json={"embedder": "sentence-transformers"})
    assert response.status_code == 422
    assert "unavailable" in response.json()["detail"]


def test_compare_finds_questions_reranking_fixes():
    # Without the reranker, abstention gates on the RRF-derived score, which
    # answers every unanswerable question; the default config abstains on them.
    response = client.post("/api/compare", json={"a": {"rerank": False}, "b": {}})
    assert response.status_code == 200
    data = response.json()
    assert data["diff"]["counts"]["fixed"] == 3
    assert data["diff"]["counts"]["broke"] == 0
    assert data["metric_deltas"]["false_answer_rate"] == pytest.approx(-1.0)
    assert data["a"]["metrics"]["false_answer_rate"] == 1.0
    assert data["b"]["metrics"]["false_answer_rate"] == 0.0


def test_playground_page_is_served_and_linked():
    page = client.get("/playground")
    assert page.status_code == 200
    assert "Playground" in page.text
    assert 'href="/playground"' in client.get("/").text


# ---- the chunk-size knob exposed a citation-offset bug --------------------------


@pytest.mark.parametrize("chunk_size,overlap", [(250, 30), (300, 40), (200, 0), (900, 135)])
def test_chunk_text_always_matches_document_offsets(chunk_size, overlap):
    from pathlib import Path

    for path in Path("sample_data").glob("*.md"):
        text = path.read_text(encoding="utf-8")
        for chunk in split_markdown(text, path.name, chunk_size, overlap):
            assert text[chunk.start : chunk.end] == chunk.text


def test_missing_eval_set_is_a_clear_error(monkeypatch, tmp_path):
    from rag_qa import api

    monkeypatch.setattr(api, "DEFAULT_QA", tmp_path / "missing.jsonl")
    response = client.get("/api/configs")
    assert response.status_code == 503
    assert "eval set not found" in response.json()["detail"]
