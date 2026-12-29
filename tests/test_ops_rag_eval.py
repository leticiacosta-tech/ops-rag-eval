from typing import Sequence
from fastapi.testclient import TestClient

from eval.runner import run_benchmark_comparison
from src.api import app
from src.corpus import PolicyDocument
from src.pipeline import ConflictAwareGraphRAG
from src.retriever import HybridRRFRetriever

client = TestClient(app)


class HallucinatingMockGenerator:
    """Test double simulating an LLM fabricating numbers and citing a nonexistent policy ID."""

    def generate(self, question: str, active_docs: Sequence[PolicyDocument]) -> str:
        return "The active dry-goods import MOQ is 999 units per SKU [POL-FAKE-999]."


def test_hybrid_rrf_retriever_ranks_relevant_policies() -> None:
    retriever = HybridRRFRetriever()
    hits = retriever.search("Class A inventory cycle-counted variance tolerance", top_k=3)
    assert len(hits) >= 1
    assert hits[0].doc.doc_id == "POL-INV-2025-V1"


def test_temporal_superseding_conflict_replaces_revoked_policy() -> None:
    engine = ConflictAwareGraphRAG()
    res = engine.run(
        "What is the current standard minimum order quantity (MOQ) for dry-goods imports?"
    )
    assert not res.abstained
    assert res.citations == ["POL-PROC-2025-V2"]
    assert "500" in res.answer
    assert "1,000" not in res.answer
    assert "POL-PROC-2023-V1->POL-PROC-2025-V2" in res.superseded_replaced
    assert res.faithfulness.passed


def test_domain_exception_routing_overrides_general_policies() -> None:
    engine = ConflictAwareGraphRAG()
    cold_res = engine.run(
        "What is the standard minimum order quantity (MOQ) per SKU for cold-chain imports?"
    )
    assert cold_res.exception_applied == "POL-COLD-2025-EX1"
    assert cold_res.citations == ["POL-COLD-2025-EX1"]
    assert "150" in cold_res.answer

    haz_res = engine.run(
        "What monthly carrier OTIF target percentage applies to hazmat deliveries and is cross-docking permitted?"
    )
    assert haz_res.exception_applied == "POL-SLA-2026-HAZ"
    assert haz_res.citations == ["POL-SLA-2026-HAZ"]
    assert "99.0%" in haz_res.answer
    assert "prohibited" in haz_res.answer.lower()


def test_out_of_scope_queries_abstain_cleanly() -> None:
    engine = ConflictAwareGraphRAG()
    res = engine.run("How many business days of paid paternity leave do warehouse staff receive?")
    assert res.abstained
    assert res.citations == []
    assert res.faithfulness.passed


def test_faithfulness_guardrail_catches_fabricated_numbers_and_citations() -> None:
    bad_engine = ConflictAwareGraphRAG(generator=HallucinatingMockGenerator())
    res = bad_engine.run(
        "What is the current standard minimum order quantity (MOQ) for dry-goods imports?"
    )
    assert not res.faithfulness.passed
    assert "POL-FAKE-999" in res.faithfulness.invalid_citations
    assert "999" in res.faithfulness.ungrounded_numbers


def test_fastapi_endpoints_and_schema_validation() -> None:
    health = client.get("/v1/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    ok_resp = client.post(
        "/v1/query",
        json={
            "question": "Up to what dollar amount can a Regional Planner approve spot air-freight expediting without VP sign-off?",
            "top_k": 3,
            "pipeline": "hybrid_graph",
        },
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["citations"] == ["POL-PROC-2025-V2"]
    assert "$7,500" in body["answer"]
    assert body["faithfulness"]["passed"] is True
    assert len(body["execution_trace"]) == 4

    bad_resp = client.post("/v1/query", json={"question": "hi"})
    assert bad_resp.status_code == 422


def test_benchmark_suite_and_endpoint_outperform_naive_baseline() -> None:
    comp = run_benchmark_comparison()
    nv = comp["naive_vector"]
    hg = comp["hybrid_graph"]
    assert hg.overall_pass_rate_pct > nv.overall_pass_rate_pct
    assert hg.conflict_exception_accuracy_pct > nv.conflict_exception_accuracy_pct
    assert hg.abstention_accuracy_pct > nv.abstention_accuracy_pct

    bench_resp = client.get("/v1/benchmark")
    assert bench_resp.status_code == 200
    assert bench_resp.json()["total_cases"] == 12
