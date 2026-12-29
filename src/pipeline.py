import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Set
import httpx

from src.corpus import (
    OPERATIONS_CORPUS,
    PolicyDocument,
    get_corpus_map,
    get_exception_policies,
)
from src.retriever import (
    HybridRRFRetriever,
    NaiveVectorRetriever,
    extract_domain_tokens,
)

CITATION_PATTERN = re.compile(r"\[([A-Z0-9-]+)\]")
NUMBER_PATTERN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
ABSTAIN_MESSAGE = (
    "ABSTAIN: Insufficient grounded policy evidence in the operations knowledge base "
    "to answer this query."
)


class GeneratorProtocol(Protocol):
    def generate(self, question: str, active_docs: Sequence[PolicyDocument]) -> str:
        ...


class RuleGroundedGenerator:
    """Deterministic greedy sentence-cover generator for reproducible offline execution & CI."""

    def generate(self, question: str, active_docs: Sequence[PolicyDocument]) -> str:
        if not active_docs:
            return ABSTAIN_MESSAGE

        primary = active_docs[0]
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", primary.content.strip())
            if s.strip()
        ]
        q_tokens = extract_domain_tokens(question)
        sent_token_sets = [extract_domain_tokens(s) for s in sentences]
        doc_matched = q_tokens & set().union(*sent_token_sets) if sent_token_sets else set()

        if not doc_matched:
            selected_indices = [0]
        else:
            uncovered = set(doc_matched)
            chosen: Set[int] = set()
            while uncovered:
                best_idx = max(
                    range(len(sentences)),
                    key=lambda idx: len(sent_token_sets[idx] & uncovered),
                )
                gain = len(sent_token_sets[best_idx] & uncovered)
                if gain == 0:
                    break
                chosen.add(best_idx)
                uncovered -= sent_token_sets[best_idx]
            selected_indices = sorted(chosen) if chosen else [0]

        merged = " ".join(sentences[idx] for idx in selected_indices)
        return f"{merged} [{primary.doc_id}]"


class OpenAICompatibleGenerator:
    """Optional external LLM adapter (e.g., OpenAI / SGLang / vLLM) configured via env vars."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, question: str, active_docs: Sequence[PolicyDocument]) -> str:
        if not active_docs:
            return ABSTAIN_MESSAGE
        context_block = "\n\n".join(
            f"[{d.doc_id}] ({d.title}, effective {d.effective_date}):\n{d.content}"
            for d in active_docs
        )
        prompt = (
            "Answer strictly using the provided active operations policies. "
            "Include exact numeric thresholds and cite the policy ID in brackets like [POL-ID]. "
            "If the context does not answer the question, reply with ABSTAIN.\n\n"
            f"Context:\n{context_block}\n\nQuestion: {question}"
        )
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        }
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=20.0,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"]).strip()


@dataclass(frozen=True)
class FaithfulnessAudit:
    passed: bool
    extracted_citations: List[str]
    invalid_citations: List[str]
    extracted_numbers: List[str]
    ungrounded_numbers: List[str]


@dataclass(frozen=True)
class TraceStep:
    node: str
    detail: str


@dataclass
class RAGResult:
    question: str
    pipeline: str
    answer: str
    abstained: bool
    citations: List[str]
    resolved_doc_ids: List[str]
    superseded_replaced: List[str] = field(default_factory=list)
    exception_applied: Optional[str] = None
    faithfulness: FaithfulnessAudit = field(
        default_factory=lambda: FaithfulnessAudit(True, [], [], [], [])
    )
    trace: List[TraceStep] = field(default_factory=list)


def audit_answer_faithfulness(
    answer: str,
    active_docs: Sequence[PolicyDocument],
    abstained: bool,
) -> FaithfulnessAudit:
    if abstained:
        citations = CITATION_PATTERN.findall(answer)
        return FaithfulnessAudit(
            passed=(len(citations) == 0),
            extracted_citations=citations,
            invalid_citations=citations,
            extracted_numbers=[],
            ungrounded_numbers=[],
        )

    active_map: Dict[str, PolicyDocument] = {
        d.doc_id: d for d in active_docs if d.status == "active"
    }
    citations = CITATION_PATTERN.findall(answer)
    invalid_citations = [cid for cid in citations if cid not in active_map]

    stripped_answer = CITATION_PATTERN.sub("", answer)
    answer_numbers = NUMBER_PATTERN.findall(stripped_answer)

    grounded_docs = [active_map[cid] for cid in citations if cid in active_map]
    allowed_numbers: Set[str] = set()
    for doc in grounded_docs:
        allowed_numbers.update(NUMBER_PATTERN.findall(f"{doc.title} {doc.content}"))

    ungrounded_numbers = [num for num in answer_numbers if num not in allowed_numbers]
    passed = (
        len(citations) > 0
        and len(invalid_citations) == 0
        and len(ungrounded_numbers) == 0
    )
    return FaithfulnessAudit(
        passed=passed,
        extracted_citations=citations,
        invalid_citations=invalid_citations,
        extracted_numbers=answer_numbers,
        ungrounded_numbers=ungrounded_numbers,
    )


class NaiveTopKRAG:
    """Baseline top-k cosine RAG without superseding filter, exception routing, or calibrated abstention."""

    def __init__(
        self,
        docs: Sequence[PolicyDocument] = OPERATIONS_CORPUS,
        generator: Optional[GeneratorProtocol] = None,
    ) -> None:
        self.retriever = NaiveVectorRetriever(docs)
        self.generator = generator or RuleGroundedGenerator()

    def run(self, question: str, top_k: int = 3) -> RAGResult:
        hits = self.retriever.search(question, top_k=top_k)
        trace = [
            TraceStep(
                node="naive_vector_retrieve",
                detail=f"Retrieved {[h.doc.doc_id for h in hits]}",
            )
        ]
        if not hits or hits[0].score <= 0.0:
            return RAGResult(
                question=question,
                pipeline="naive_vector",
                answer=ABSTAIN_MESSAGE,
                abstained=True,
                citations=[],
                resolved_doc_ids=[],
                trace=trace,
            )

        ranked_docs = [h.doc for h in hits]
        answer = self.generator.generate(question, ranked_docs)
        citations = CITATION_PATTERN.findall(answer)
        audit = audit_answer_faithfulness(answer, ranked_docs, abstained=False)
        return RAGResult(
            question=question,
            pipeline="naive_vector",
            answer=answer,
            abstained=False,
            citations=citations,
            resolved_doc_ids=[d.doc_id for d in ranked_docs],
            faithfulness=audit,
            trace=trace,
        )


class ConflictAwareGraphRAG:
    """4-node stateful RAG pipeline resolving temporal superseding rules, exceptions, and hallucinations."""

    def __init__(
        self,
        docs: Sequence[PolicyDocument] = OPERATIONS_CORPUS,
        generator: Optional[GeneratorProtocol] = None,
    ) -> None:
        self.docs = tuple(docs)
        self.corpus_map = get_corpus_map(self.docs)
        self.exception_policies = get_exception_policies(self.docs)
        self.retriever = HybridRRFRetriever(self.docs)
        self.generator = generator or RuleGroundedGenerator()

    def run(self, question: str, top_k: int = 3) -> RAGResult:
        trace: List[TraceStep] = []

        # Node 1: Hybrid BM25 + TF-IDF RRF Retrieval
        raw_hits = self.retriever.search(question, top_k=max(top_k + 1, 4))
        trace.append(
            TraceStep(
                node="hybrid_retrieve",
                detail=f"RRF candidates={[h.doc.doc_id for h in raw_hits]}",
            )
        )

        # Node 2: Temporal Precedence, Exception Routing & Grounding Sufficiency
        resolved_docs: List[PolicyDocument] = []
        seen_ids: Set[str] = set()
        superseded_replaced: List[str] = []
        exception_applied: Optional[str] = None

        q_lower = question.lower()
        for exc_doc in self.exception_policies:
            if any(trig in q_lower for trig in exc_doc.exception_triggers):
                resolved_docs.append(exc_doc)
                seen_ids.add(exc_doc.doc_id)
                exception_applied = exc_doc.doc_id
                break

        for hit in raw_hits:
            candidate = hit.doc
            if candidate.status == "superseded" and candidate.superseded_by:
                replacement = self.corpus_map.get(candidate.superseded_by)
                if replacement and replacement.status == "active":
                    superseded_replaced.append(
                        f"{candidate.doc_id}->{replacement.doc_id}"
                    )
                    candidate = replacement
            if candidate.status == "active" and candidate.doc_id not in seen_ids:
                resolved_docs.append(candidate)
                seen_ids.add(candidate.doc_id)

        resolved_docs = resolved_docs[:top_k]

        q_domain = extract_domain_tokens(question)
        best_overlap = 0
        if resolved_docs and q_domain:
            primary_tokens = extract_domain_tokens(
                f"{resolved_docs[0].title} {resolved_docs[0].content}"
            )
            best_overlap = len(q_domain & primary_tokens)

        coverage_ratio = (best_overlap / len(q_domain)) if q_domain else 0.0
        insufficient_evidence = (
            not resolved_docs
            or len(q_domain) == 0
            or best_overlap < 2
            or coverage_ratio < 0.30
        )

        trace.append(
            TraceStep(
                node="resolve_conflicts",
                detail=(
                    f"active={[d.doc_id for d in resolved_docs]}, "
                    f"superseded_swaps={superseded_replaced}, "
                    f"exception={exception_applied}, "
                    f"domain_overlap={best_overlap}/{len(q_domain)} ({coverage_ratio:.2f})"
                ),
            )
        )

        if insufficient_evidence:
            trace.append(
                TraceStep(
                    node="abstain_guard",
                    detail="Triggered abstention due to insufficient domain token grounding.",
                )
            )
            audit = audit_answer_faithfulness(ABSTAIN_MESSAGE, [], abstained=True)
            return RAGResult(
                question=question,
                pipeline="hybrid_graph",
                answer=ABSTAIN_MESSAGE,
                abstained=True,
                citations=[],
                resolved_doc_ids=[],
                superseded_replaced=superseded_replaced,
                exception_applied=exception_applied,
                faithfulness=audit,
                trace=trace,
            )

        # Node 3: Grounded Synthesis
        answer = self.generator.generate(question, resolved_docs)
        trace.append(
            TraceStep(
                node="grounded_synthesize",
                detail=f"Synthesized response citing primary={resolved_docs[0].doc_id}",
            )
        )

        # Node 4: Deterministic Citation & Numeric Faithfulness Audit
        audit = audit_answer_faithfulness(answer, resolved_docs, abstained=False)
        trace.append(
            TraceStep(
                node="audit_faithfulness",
                detail=(
                    f"passed={audit.passed}, citations={audit.extracted_citations}, "
                    f"ungrounded_numbers={audit.ungrounded_numbers}"
                ),
            )
        )

        return RAGResult(
            question=question,
            pipeline="hybrid_graph",
            answer=answer,
            abstained=False,
            citations=audit.extracted_citations,
            resolved_doc_ids=[d.doc_id for d in resolved_docs],
            superseded_replaced=superseded_replaced,
            exception_applied=exception_applied,
            faithfulness=audit,
            trace=trace,
        )
