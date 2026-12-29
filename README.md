# Operational Policy RAG & Deterministic Evaluation Engine (`ops-rag-eval`)

Containerized **FastAPI** RAG microservice and **deterministic LLM evaluation suite** designed to expose and resolve real-world enterprise knowledge-base failure modes: **superseded policy amendments**, **category/regional operational exceptions**, **numeric hallucinations**, and **out-of-scope abstention traps**.

![Operational RAG Benchmark](assets/rag_eval_benchmark.png)

## Why Naive Enterprise RAG Fails in Operations

Standard top-$k$ vector similarity pipelines frequently fail when deployed over corporate procurement, logistics SLA, and inventory SOPs:
- **Temporal precedence collisions:** Legacy policies (`2023`/`2024`) often have higher keyword density than concise `2025`/`2026` amendments, causing vector search to cite revoked MOQs, carrier OTIF targets, and approval limits.
- **Exception shadowing:** General dry-goods or domestic SLA rules outscore specialized addenda (such as **Cold-Chain** shelf-life caps or **Hazmat** cross-docking prohibitions) on broad terms like *"minimum order quantity"* or *"carrier OTIF"*.
- **Uncalibrated abstention & numeric drift:** Boilerplate overlap (*"warehouse"*, *"business days"*, *"monthly percentage"*) tricks uncalibrated retrievers into answering out-of-scope HR or finance queries with fabricated or mismatched citations.

## 4-Node Stateful Graph Architecture

1. **`hybrid_retrieve` (`src/retriever.py`):** Fuses **Okapi BM25** lexical scoring with smoothed **TF-IDF Cosine Similarity** via **Reciprocal Rank Fusion (RRF, $k=60$)**.
2. **`resolve_conflicts` (`src/pipeline.py`):** Traverses policy lineage metadata (`superseded_by`, `exception_to`, `exception_triggers`) to swap revoked policies for active amendments, elevate domain-specific addenda, and enforce domain-token grounding sufficiency before synthesis.
3. **`grounded_synthesize` (`src/pipeline.py`):** Pluggable `GeneratorProtocol` supporting offline deterministic greedy sentence-cover synthesis in CI alongside an `OpenAICompatibleGenerator` (`httpx`) for live LLM endpoints.
4. **`audit_faithfulness` (`src/pipeline.py`):** Deterministic post-generation guardrail verifying that every bracketed `[POL-ID]` citation belongs to active resolved context and every numeric claim appears verbatim in the cited policy text, emitting a full node-by-node `execution_trace`.

## Deterministic Benchmark Results (`12` Golden Cases, No LLM-as-a-Judge)

| Metric | Naive Top-k Vector RAG | Conflict-Aware Hybrid Graph RAG | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Benchmark Pass Rate** | 25.0% | **100.0%** | +75.0 pp |
| **Active Policy Recall@3** | 100.0% | **100.0%** | +0.0 pp |
| **Conflict & Exception Resolution** | 14.3% | **100.0%** | +85.7 pp |
| **Citation & Numeric Faithfulness** | 33.3% | **100.0%** | +66.7 pp |
| **Out-of-Scope Abstention Accuracy** | 0.0% | **100.0%** | +100.0 pp |

## Repository Structure

```text
ops-rag-eval/
├── assets/
│   └── rag_eval_benchmark.png
├── eval/
│   ├── dataset.py          # 12 golden cases across 4 operational failure-mode categories
│   └── runner.py           # Deterministic Recall@3, conflict, faithfulness & abstention scorer
├── src/
│   ├── api.py              # FastAPI REST endpoints (/v1/health, /v1/query, /v1/benchmark)
│   ├── corpus.py           # Supply chain & SLA policy corpus with superseding/exception lineage
│   ├── pipeline.py         # 4-node stateful RAG graph, GeneratorProtocol & faithfulness guardrail
│   ├── retriever.py        # Okapi BM25 + TF-IDF Reciprocal Rank Fusion (RRF) engine
│   ├── schemas.py          # Pydantic v2 request/response & execution-trace contracts
│   └── cli.py              # CLI benchmark runner, chart & report generator
├── tests/
│   └── test_ops_rag_eval.py
├── Dockerfile
└── .github/workflows/
    └── tests.yml           # Automated pytest CI pipeline
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit, guardrail, and FastAPI integration tests
python -m pytest -v

# Reproduce deterministic RAG evaluation benchmark and chart
python -m src.cli

# Launch interactive FastAPI Swagger UI at http://127.0.0.1:8000/docs
uvicorn src.api:app --reload
```
