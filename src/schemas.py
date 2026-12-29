from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
    pipeline: Literal["hybrid_graph", "naive_vector"] = "hybrid_graph"


class FaithfulnessSchema(BaseModel):
    passed: bool
    extracted_citations: List[str]
    invalid_citations: List[str]
    extracted_numbers: List[str]
    ungrounded_numbers: List[str]


class TraceStepSchema(BaseModel):
    node: str
    detail: str


class QueryResponse(BaseModel):
    question: str
    pipeline: str
    answer: str
    abstained: bool
    citations: List[str]
    resolved_doc_ids: List[str]
    superseded_replaced: List[str]
    exception_applied: Optional[str]
    faithfulness: FaithfulnessSchema
    execution_trace: List[TraceStepSchema]


class PipelineBenchmarkSchema(BaseModel):
    pipeline_name: str
    overall_pass_rate_pct: float
    active_recall_at_3_pct: float
    conflict_exception_accuracy_pct: float
    faithfulness_rate_pct: float
    abstention_accuracy_pct: float
    category_accuracy_pct: Dict[str, float]


class BenchmarkComparisonResponse(BaseModel):
    total_cases: int
    naive_vector: PipelineBenchmarkSchema
    hybrid_graph: PipelineBenchmarkSchema
