from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PolicyDocument:
    doc_id: str
    title: str
    effective_date: str
    status: str  # "active" or "superseded"
    domain: str
    content: str
    superseded_by: Optional[str] = None
    supersedes: Optional[str] = None
    exception_to: Optional[str] = None
    exception_triggers: Tuple[str, ...] = ()


OPERATIONS_CORPUS: Tuple[PolicyDocument, ...] = (
    PolicyDocument(
        doc_id="POL-PROC-2023-V1",
        title="Standard Dry-Goods Import Minimum Order Quantity (MOQ) & Expediting Policy",
        effective_date="2023-01-15",
        status="superseded",
        domain="procurement",
        superseded_by="POL-PROC-2025-V2",
        content=(
            "For standard dry-goods imports, the minimum order quantity (MOQ) is 1,000 units "
            "per SKU with a 10-day lead-time buffer. A Regional Planner can approve spot "
            "air-freight expediting without VP sign-off up to a $15,000 dollar amount."
        ),
    ),
    PolicyDocument(
        doc_id="POL-PROC-2025-V2",
        title="2025 Global Procurement Governance & Freight Amendment",
        effective_date="2025-03-01",
        status="active",
        domain="procurement",
        supersedes="POL-PROC-2023-V1",
        content=(
            "Amended dry-goods import threshold reduces the active MOQ to 500 units per SKU "
            "alongside a 14-day safety buffer. Regional Planner authority for spot air-freight "
            "expediting is capped at $7,500; requests exceeding $7,500 require VP Supply Chain sign-off."
        ),
    ),
    PolicyDocument(
        doc_id="POL-COLD-2025-EX1",
        title="Perishable & Cold-Chain Handling Exception Addendum",
        effective_date="2025-04-10",
        status="active",
        domain="cold_chain",
        exception_to="POL-PROC-2025-V2",
        exception_triggers=("cold-chain", "perishable", "refrigerated", "reefer"),
        content=(
            "Exception overriding general import rules for cold-chain and perishable goods: "
            "refrigerated order batches are capped at 150 units per SKU and shipped at 2°C to 8°C. "
            "Shipments must enter mandatory quarantine if a temperature excursion above 8°C exceeds 45 minutes."
        ),
    ),
    PolicyDocument(
        doc_id="POL-SLA-2024-V1",
        title="Standard Monthly Carrier OTIF Target & Late Delivery Penalty SLA",
        effective_date="2024-02-01",
        status="superseded",
        domain="logistics_sla",
        superseded_by="POL-SLA-2026-V2",
        content=(
            "The standard monthly carrier OTIF target percentage is 93.0%. Late carrier "
            "deliveries arriving after 48 hours incur a 2% invoice penalty."
        ),
    ),
    PolicyDocument(
        doc_id="POL-SLA-2026-V2",
        title="2026 Carrier Compliance & Dock Turnaround Addendum",
        effective_date="2026-01-10",
        status="active",
        domain="logistics_sla",
        supersedes="POL-SLA-2024-V1",
        content=(
            "Active carrier OTIF compliance benchmark is 96.5% monthly across domestic lanes. "
            "Delayed carrier deliveries exceeding 24 hours incur a 4% invoice penalty, with "
            "2 hours free dock turnaround before $85/hour detention."
        ),
    ),
    PolicyDocument(
        doc_id="POL-SLA-2026-HAZ",
        title="Hazardous Materials (Hazmat) Transport Exception Addendum",
        effective_date="2026-02-15",
        status="active",
        domain="hazmat_sla",
        exception_to="POL-SLA-2026-V2",
        exception_triggers=("hazmat", "hazardous"),
        content=(
            "Exception overriding general carrier SLA rules for hazmat deliveries: hazardous "
            "shipments require 99.0% OTIF compliance and dual-driver manifest verification. "
            "Regional hub cross-docking consolidation is strictly prohibited for hazmat cargo."
        ),
    ),
    PolicyDocument(
        doc_id="POL-INV-2025-V1",
        title="Warehouse Cycle Counting & Shrinkage Write-Off Policy",
        effective_date="2025-06-01",
        status="active",
        domain="inventory_control",
        content=(
            "Class A inventory SKUs are cycle-counted every 30 days with a 0.5% variance tolerance, "
            "Class B every 60 days (1.5%), and Class C every 90 days (3.0%). Inventory shrinkage "
            "write-offs above $10,000 require Finance Controller dual approval."
        ),
    ),
    PolicyDocument(
        doc_id="POL-RET-2025-V1",
        title="Reverse Logistics & Vendor RMA Chargeback Policy",
        effective_date="2025-08-15",
        status="active",
        domain="reverse_logistics",
        content=(
            "Defective vendor batches exceeding a 3.5% defect rate threshold qualify for full "
            "RMA chargeback and return freight recovery within 21 business days of warehouse receipt."
        ),
    ),
)


def get_corpus_map(
    docs: Tuple[PolicyDocument, ...] = OPERATIONS_CORPUS,
) -> Dict[str, PolicyDocument]:
    return {doc.doc_id: doc for doc in docs}


def get_exception_policies(
    docs: Tuple[PolicyDocument, ...] = OPERATIONS_CORPUS,
) -> List[PolicyDocument]:
    return [doc for doc in docs if doc.status == "active" and doc.exception_triggers]
