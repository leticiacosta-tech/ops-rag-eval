from dataclasses import dataclass
from typing import Dict, List, Sequence

from eval.dataset import BENCHMARK_CASES, EvalCase
from src.pipeline import ConflictAwareGraphRAG, NaiveTopKRAG, RAGResult


@dataclass(frozen=True)
class PipelineEvalMetrics:
    pipeline_name: str
    overall_pass_rate_pct: float
    active_recall_at_3_pct: float
    conflict_exception_accuracy_pct: float
    faithfulness_rate_pct: float
    abstention_accuracy_pct: float
    category_accuracy_pct: Dict[str, float]


def evaluate_single_case(case: EvalCase, res: RAGResult) -> bool:
    if case.should_abstain:
        return res.abstained and len(res.citations) == 0

    if res.abstained or not res.faithfulness.passed:
        return False

    if case.expected_doc_id not in res.citations:
        return False

    ans_lower = res.answer.lower()
    if any(req.lower() not in ans_lower for req in case.required_substrings):
        return False
    if any(forb.lower() in ans_lower for forb in case.forbidden_substrings):
        return False
    return True


def score_pipeline(
    pipeline_name: str,
    runner: object,
    cases: Sequence[EvalCase] = BENCHMARK_CASES,
) -> PipelineEvalMetrics:
    answerable_cases = [c for c in cases if not c.should_abstain]
    conflict_cases = [
        c for c in cases if c.category in ("temporal_conflict", "domain_exception")
    ]
    oos_cases = [c for c in cases if c.should_abstain]

    case_passes: List[bool] = []
    recall_hits = 0
    conflict_passes = 0
    faithful_hits = 0
    oos_passes = 0

    cat_totals: Dict[str, int] = {}
    cat_hits: Dict[str, int] = {}

    for case in cases:
        res: RAGResult = runner.run(case.question, top_k=3)  # type: ignore[attr-defined]
        passed = evaluate_single_case(case, res)
        case_passes.append(passed)

        cat_totals[case.category] = cat_totals.get(case.category, 0) + 1
        if passed:
            cat_hits[case.category] = cat_hits.get(case.category, 0) + 1

        if not case.should_abstain:
            if case.expected_doc_id in res.resolved_doc_ids[:3]:
                recall_hits += 1
            if not res.abstained and res.faithfulness.passed:
                faithful_hits += 1
        else:
            if passed:
                oos_passes += 1

        if case.category in ("temporal_conflict", "domain_exception") and passed:
            conflict_passes += 1

    cat_acc = {
        cat: round(100.0 * cat_hits.get(cat, 0) / total, 1)
        for cat, total in cat_totals.items()
    }

    return PipelineEvalMetrics(
        pipeline_name=pipeline_name,
        overall_pass_rate_pct=round(100.0 * sum(case_passes) / len(cases), 1),
        active_recall_at_3_pct=round(100.0 * recall_hits / len(answerable_cases), 1),
        conflict_exception_accuracy_pct=round(
            100.0 * conflict_passes / len(conflict_cases), 1
        ),
        faithfulness_rate_pct=round(100.0 * faithful_hits / len(answerable_cases), 1),
        abstention_accuracy_pct=round(100.0 * oos_passes / len(oos_cases), 1),
        category_accuracy_pct=cat_acc,
    )


def run_benchmark_comparison() -> Dict[str, PipelineEvalMetrics]:
    naive_metrics = score_pipeline("Naive Top-k Vector RAG", NaiveTopKRAG())
    graph_metrics = score_pipeline(
        "Conflict-Aware Hybrid Graph RAG", ConflictAwareGraphRAG()
    )
    return {
        "naive_vector": naive_metrics,
        "hybrid_graph": graph_metrics,
    }
