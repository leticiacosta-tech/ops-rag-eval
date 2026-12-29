from dataclasses import asdict
from fastapi import FastAPI

from eval.dataset import BENCHMARK_CASES
from eval.runner import run_benchmark_comparison
from src.pipeline import ConflictAwareGraphRAG, NaiveTopKRAG
from src.schemas import (
    BenchmarkComparisonResponse,
    FaithfulnessSchema,
    PipelineBenchmarkSchema,
    QueryRequest,
    QueryResponse,
    TraceStepSchema,
)

app = FastAPI(
    title="Operational Policy RAG & Deterministic Evaluation API",
    version="1.0.0",
    description=(
        "Conflict-aware operational RAG service with Hybrid BM25+TF-IDF RRF retrieval, "
        "temporal superseding & exception routing, and deterministic citation/numeric faithfulness auditing."
    ),
)

_graph_engine = ConflictAwareGraphRAG()
_naive_engine = NaiveTopKRAG()


@app.get("/v1/health")
def health_check() -> dict:
    return {"status": "ok", "engine": "ops-rag-hybrid-graph-v1"}


@app.post("/v1/query", response_model=QueryResponse)
def query_policies(req: QueryRequest) -> QueryResponse:
    engine = _graph_engine if req.pipeline == "hybrid_graph" else _naive_engine
    res = engine.run(req.question, top_k=req.top_k)
    return QueryResponse(
        question=res.question,
        pipeline=res.pipeline,
        answer=res.answer,
        abstained=res.abstained,
        citations=res.citations,
        resolved_doc_ids=res.resolved_doc_ids,
        superseded_replaced=res.superseded_replaced,
        exception_applied=res.exception_applied,
        faithfulness=FaithfulnessSchema(**asdict(res.faithfulness)),
        execution_trace=[TraceStepSchema(**asdict(step)) for step in res.trace],
    )


@app.get("/v1/benchmark", response_model=BenchmarkComparisonResponse)
def get_benchmark_report() -> BenchmarkComparisonResponse:
    comp = run_benchmark_comparison()
    return BenchmarkComparisonResponse(
        total_cases=len(BENCHMARK_CASES),
        naive_vector=PipelineBenchmarkSchema(**asdict(comp["naive_vector"])),
        hybrid_graph=PipelineBenchmarkSchema(**asdict(comp["hybrid_graph"])),
    )
