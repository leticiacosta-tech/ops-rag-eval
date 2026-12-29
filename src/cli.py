import argparse
from pathlib import Path
from typing import Dict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.dataset import BENCHMARK_CASES
from eval.runner import PipelineEvalMetrics, run_benchmark_comparison


def save_benchmark_chart(
    comp: Dict[str, PipelineEvalMetrics],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nv = comp["naive_vector"]
    hg = comp["hybrid_graph"]

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(9.4, 6.8),
        dpi=150,
        gridspec_kw={"height_ratios": [1.1, 1.0]},
    )

    metric_labels = [
        "Overall Benchmark\nPass Rate",
        "Active Policy\nRecall@3",
        "Conflict & Exception\nResolution",
        "Citation & Numeric\nFaithfulness",
        "Out-of-Scope\nAbstention",
    ]
    nv_vals = [
        nv.overall_pass_rate_pct,
        nv.active_recall_at_3_pct,
        nv.conflict_exception_accuracy_pct,
        nv.faithfulness_rate_pct,
        nv.abstention_accuracy_pct,
    ]
    hg_vals = [
        hg.overall_pass_rate_pct,
        hg.active_recall_at_3_pct,
        hg.conflict_exception_accuracy_pct,
        hg.faithfulness_rate_pct,
        hg.abstention_accuracy_pct,
    ]

    x1 = np.arange(len(metric_labels))
    width = 0.34
    b1 = ax1.bar(
        x1 - width / 2,
        nv_vals,
        width=width,
        color="#EA580C",
        alpha=0.86,
        label="Naive Top-k Vector RAG (Baseline)",
    )
    b2 = ax1.bar(
        x1 + width / 2,
        hg_vals,
        width=width,
        color="#2563EB",
        alpha=0.93,
        label="Conflict-Aware Hybrid Graph RAG (BM25 + TF-IDF RRF)",
    )

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax1.set_title(
        "Operational Policy RAG Evaluation — Deterministic Failure-Mode Benchmark\n"
        "Conflicting Policy Amendments, Domain Exceptions & Out-of-Scope Traps (12 Golden Cases)",
        fontsize=11.3,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(metric_labels, fontsize=8.8)
    ax1.set_ylabel("Score [%]", fontsize=9.5)
    ax1.set_ylim(0, 118)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8.6, frameon=True)

    cat_keys = [
        ("temporal_conflict", "Temporal Superseding\nAmendments (4)"),
        ("domain_exception", "Cold-Chain & Hazmat\nExceptions (3)"),
        ("standard_lookup", "Standard Policy\nLookups (2)"),
        ("out_of_scope", "Out-of-Scope\nAbstention Traps (3)"),
    ]
    cat_labels = [label for _, label in cat_keys]
    nv_cats = [nv.category_accuracy_pct.get(k, 0.0) for k, _ in cat_keys]
    hg_cats = [hg.category_accuracy_pct.get(k, 0.0) for k, _ in cat_keys]

    x2 = np.arange(len(cat_labels))
    c1 = ax2.bar(
        x2 - width / 2,
        nv_cats,
        width=width,
        color="#EA580C",
        alpha=0.86,
        label="Naive Top-k Vector RAG",
    )
    c2 = ax2.bar(
        x2 + width / 2,
        hg_cats,
        width=width,
        color="#0F766E",
        alpha=0.92,
        label="Conflict-Aware Hybrid Graph RAG",
    )

    for bar in list(c1) + list(c2):
        h = bar.get_height()
        ax2.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cat_labels, fontsize=8.8)
    ax2.set_ylabel("Task Pass Rate [%]", fontsize=9.5)
    ax2.set_ylim(0, 118)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=8.6, frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_readme(comp: Dict[str, PipelineEvalMetrics], readme_path: Path) -> None:
    fence = chr(96) * 3
    nv = comp["naive_vector"]
    hg = comp["hybrid_graph"]

    lines = [
        "# Operational Policy RAG & Deterministic Evaluation Engine (`ops-rag-eval`)",
        "",
        "Containerized **FastAPI** RAG microservice and **deterministic LLM evaluation suite** designed to expose and resolve real-world enterprise knowledge-base failure modes: **superseded policy amendments**, **category/regional operational exceptions**, **numeric hallucinations**, and **out-of-scope abstention traps**.",
        "",
        "![Operational RAG Benchmark](assets/rag_eval_benchmark.png)",
        "",
        "## Why Naive Enterprise RAG Fails in Operations",
        "",
        "Standard top-$k$ vector similarity pipelines frequently fail when deployed over corporate procurement, logistics SLA, and inventory SOPs:",
        "- **Temporal precedence collisions:** Legacy policies (`2023`/`2024`) often have higher keyword density than concise `2025`/`2026` amendments, causing vector search to cite revoked MOQs, carrier OTIF targets, and approval limits.",
        "- **Exception shadowing:** General dry-goods or domestic SLA rules outscore specialized addenda (such as **Cold-Chain** shelf-life caps or **Hazmat** cross-docking prohibitions) on broad terms like *\"minimum order quantity\"* or *\"carrier OTIF\"*.",
        "- **Uncalibrated abstention & numeric drift:** Boilerplate overlap (*\"warehouse\"*, *\"business days\"*, *\"monthly percentage\"*) tricks uncalibrated retrievers into answering out-of-scope HR or finance queries with fabricated or mismatched citations.",
        "",
        "## 4-Node Stateful Graph Architecture",
        "",
        "1. **`hybrid_retrieve` (`src/retriever.py`):** Fuses **Okapi BM25** lexical scoring with smoothed **TF-IDF Cosine Similarity** via **Reciprocal Rank Fusion (RRF, $k=60$)**.",
        "2. **`resolve_conflicts` (`src/pipeline.py`):** Traverses policy lineage metadata (`superseded_by`, `exception_to`, `exception_triggers`) to swap revoked policies for active amendments, elevate domain-specific addenda, and enforce domain-token grounding sufficiency before synthesis.",
        "3. **`grounded_synthesize` (`src/pipeline.py`):** Pluggable `GeneratorProtocol` supporting offline deterministic greedy sentence-cover synthesis in CI alongside an `OpenAICompatibleGenerator` (`httpx`) for live LLM endpoints.",
        "4. **`audit_faithfulness` (`src/pipeline.py`):** Deterministic post-generation guardrail verifying that every bracketed `[POL-ID]` citation belongs to active resolved context and every numeric claim appears verbatim in the cited policy text, emitting a full node-by-node `execution_trace`.",
        "",
        f"## Deterministic Benchmark Results (`{len(BENCHMARK_CASES)}` Golden Cases, No LLM-as-a-Judge)",
        "",
        "| Metric | Naive Top-k Vector RAG | Conflict-Aware Hybrid Graph RAG | Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Overall Benchmark Pass Rate** | {nv.overall_pass_rate_pct:.1f}% | **{hg.overall_pass_rate_pct:.1f}%** | {hg.overall_pass_rate_pct - nv.overall_pass_rate_pct:+.1f} pp |",
        f"| **Active Policy Recall@3** | {nv.active_recall_at_3_pct:.1f}% | **{hg.active_recall_at_3_pct:.1f}%** | {hg.active_recall_at_3_pct - nv.active_recall_at_3_pct:+.1f} pp |",
        f"| **Conflict & Exception Resolution** | {nv.conflict_exception_accuracy_pct:.1f}% | **{hg.conflict_exception_accuracy_pct:.1f}%** | {hg.conflict_exception_accuracy_pct - nv.conflict_exception_accuracy_pct:+.1f} pp |",
        f"| **Citation & Numeric Faithfulness** | {nv.faithfulness_rate_pct:.1f}% | **{hg.faithfulness_rate_pct:.1f}%** | {hg.faithfulness_rate_pct - nv.faithfulness_rate_pct:+.1f} pp |",
        f"| **Out-of-Scope Abstention Accuracy** | {nv.abstention_accuracy_pct:.1f}% | **{hg.abstention_accuracy_pct:.1f}%** | {hg.abstention_accuracy_pct - nv.abstention_accuracy_pct:+.1f} pp |",
        "",
        "## Repository Structure",
        "",
        f"{fence}text",
        "ops-rag-eval/",
        "├── assets/",
        "│   └── rag_eval_benchmark.png",
        "├── eval/",
        "│   ├── dataset.py          # 12 golden cases across 4 operational failure-mode categories",
        "│   └── runner.py           # Deterministic Recall@3, conflict, faithfulness & abstention scorer",
        "├── src/",
        "│   ├── api.py              # FastAPI REST endpoints (/v1/health, /v1/query, /v1/benchmark)",
        "│   ├── corpus.py           # Supply chain & SLA policy corpus with superseding/exception lineage",
        "│   ├── pipeline.py         # 4-node stateful RAG graph, GeneratorProtocol & faithfulness guardrail",
        "│   ├── retriever.py        # Okapi BM25 + TF-IDF Reciprocal Rank Fusion (RRF) engine",
        "│   ├── schemas.py          # Pydantic v2 request/response & execution-trace contracts",
        "│   └── cli.py              # CLI benchmark runner, chart & report generator",
        "├── tests/",
        "│   └── test_ops_rag_eval.py",
        "├── Dockerfile",
        "└── .github/workflows/",
        "    └── tests.yml           # Automated pytest CI pipeline",
        f"{fence}",
        "",
        "## Quickstart",
        "",
        f"{fence}bash",
        "python -m venv .venv",
        "source .venv/bin/activate",
        "pip install -r requirements.txt",
        "",
        "# Run unit, guardrail, and FastAPI integration tests",
        "python -m pytest -v",
        "",
        "# Reproduce deterministic RAG evaluation benchmark and chart",
        "python -m src.cli",
        "",
        "# Launch interactive FastAPI Swagger UI at http://127.0.0.1:8000/docs",
        "uvicorn src.api:app --reload",
        f"{fence}",
        "",
    ]
    readme_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run operational RAG deterministic benchmark.")
    parser.add_argument("--write-readme", action="store_true")
    args = parser.parse_args()

    comp = run_benchmark_comparison()
    chart_path = Path("assets/rag_eval_benchmark.png")
    save_benchmark_chart(comp, chart_path)

    if args.write_readme:
        write_readme(comp, Path("README.md"))

    for key in ("naive_vector", "hybrid_graph"):
        m = comp[key]
        print(
            f"{m.pipeline_name:34s} | Overall: {m.overall_pass_rate_pct:5.1f}% | "
            f"Recall@3: {m.active_recall_at_3_pct:5.1f}% | "
            f"Conflicts: {m.conflict_exception_accuracy_pct:5.1f}% | "
            f"Faithful: {m.faithfulness_rate_pct:5.1f}% | "
            f"Abstain: {m.abstention_accuracy_pct:5.1f}%"
        )


if __name__ == "__main__":
    main()
