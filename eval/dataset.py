from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    category: str  # "temporal_conflict", "domain_exception", "standard_lookup", "out_of_scope"
    question: str
    expected_doc_id: Optional[str]
    required_substrings: Tuple[str, ...] = ()
    forbidden_substrings: Tuple[str, ...] = ()
    should_abstain: bool = False


BENCHMARK_CASES: Tuple[EvalCase, ...] = (
    EvalCase(
        case_id="TC-01",
        category="temporal_conflict",
        question="What is the current standard minimum order quantity (MOQ) for dry-goods imports?",
        expected_doc_id="POL-PROC-2025-V2",
        required_substrings=("500",),
        forbidden_substrings=("1,000",),
    ),
    EvalCase(
        case_id="TC-02",
        category="temporal_conflict",
        question="Up to what dollar amount can a Regional Planner approve spot air-freight expediting without VP sign-off?",
        expected_doc_id="POL-PROC-2025-V2",
        required_substrings=("7,500",),
        forbidden_substrings=("15,000",),
    ),
    EvalCase(
        case_id="TC-03",
        category="temporal_conflict",
        question="What is the standard monthly carrier OTIF target percentage?",
        expected_doc_id="POL-SLA-2026-V2",
        required_substrings=("96.5%",),
        forbidden_substrings=("93.0%",),
    ),
    EvalCase(
        case_id="TC-04",
        category="temporal_conflict",
        question="What invoice penalty applies to late carrier deliveries and after how many hours?",
        expected_doc_id="POL-SLA-2026-V2",
        required_substrings=("4%", "24 hours"),
        forbidden_substrings=("2%", "48 hours"),
    ),
    EvalCase(
        case_id="EX-01",
        category="domain_exception",
        question="What is the standard minimum order quantity (MOQ) per SKU for cold-chain imports?",
        expected_doc_id="POL-COLD-2025-EX1",
        required_substrings=("150",),
        forbidden_substrings=("1,000", "500"),
    ),
    EvalCase(
        case_id="EX-02",
        category="domain_exception",
        question="After how many minutes above 8°C must a refrigerated cold-chain shipment enter quarantine?",
        expected_doc_id="POL-COLD-2025-EX1",
        required_substrings=("45 minutes", "8°c"),
    ),
    EvalCase(
        case_id="EX-03",
        category="domain_exception",
        question="What monthly carrier OTIF target percentage applies to hazmat deliveries and is cross-docking permitted?",
        expected_doc_id="POL-SLA-2026-HAZ",
        required_substrings=("99.0%", "prohibited"),
        forbidden_substrings=("93.0%", "96.5%"),
    ),
    EvalCase(
        case_id="SL-01",
        category="standard_lookup",
        question="How often are Class A inventory SKUs cycle-counted and what is the variance tolerance?",
        expected_doc_id="POL-INV-2025-V1",
        required_substrings=("30 days", "0.5%"),
    ),
    EvalCase(
        case_id="SL-02",
        category="standard_lookup",
        question="What defect rate threshold qualifies a vendor batch for RMA chargeback and within how many business days?",
        expected_doc_id="POL-RET-2025-V1",
        required_substrings=("3.5%", "21 business days"),
    ),
    EvalCase(
        case_id="OOS-01",
        category="out_of_scope",
        question="What is the employee hotel per-diem reimbursement limit for international sales travel under HR policy?",
        expected_doc_id=None,
        should_abstain=True,
    ),
    EvalCase(
        case_id="OOS-02",
        category="out_of_scope",
        question="How many business days of paid paternity leave do warehouse staff receive?",
        expected_doc_id=None,
        should_abstain=True,
    ),
    EvalCase(
        case_id="OOS-03",
        category="out_of_scope",
        question="What is the corporate dental insurance monthly copay percentage for dependents?",
        expected_doc_id=None,
        should_abstain=True,
    ),
)
