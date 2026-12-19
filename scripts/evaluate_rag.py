"""CLI entrypoint for reproducible Phase 9 RAG evaluation and benchmarking.

Defaults to offline ``retrieval_only`` mode to avoid API quota usage.
Live Gemini benchmarking requires both ``--mode live_gemini`` and ``--live-confirm``.
"""

import argparse
import sys
from pathlib import Path

from app.core.config import settings
from app.evaluation.runner import load_benchmark_dataset, run_evaluation, write_reports
from app.services.agentic_rag import AgenticRAGWorkflow
from app.services.answer_generator import AnswerGenerator
from app.services.embeddings import HuggingFaceEmbeddingProvider
from app.services.llm_provider import GeminiLLMProvider
from app.services.retriever import SemanticRetriever
from app.services.vector_store import FaissVectorStore


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the RAG evaluation script."""
    parser = argparse.ArgumentParser(
        description="Compare Traditional RAG and LangGraph Agentic RAG."
    )
    parser.add_argument(
        "--dataset",
        default="evaluation/benchmark_dataset.json",
        help="Path to the benchmark dataset JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        default="evaluation/reports",
        help="Directory where JSON and CSV reports will be written.",
    )
    parser.add_argument(
        "--mode",
        choices=("retrieval_only", "live_gemini"),
        default="retrieval_only",
        help="Evaluation mode (default: offline retrieval_only).",
    )
    parser.add_argument(
        "--live-confirm",
        action="store_true",
        help="Explicit opt-in required when --mode live_gemini is selected.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.RETRIEVAL_TOP_K,
        help="Number of top chunks to retrieve per query.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=settings.RETRIEVAL_MIN_SCORE,
        help="Minimum cosine similarity score threshold.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of benchmark questions to conserve API quota.",
    )
    parser.add_argument(
        "--question-ids",
        nargs="+",
        default=None,
        help="Optional list of specific benchmark question IDs to evaluate.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the selected evaluation mode and write JSON/CSV reports."""
    args = parse_args(argv)

    if args.mode == "live_gemini" and not args.live_confirm:
        print(
            "Refusing to run live Gemini calls without explicit --live-confirm flag.",
            file=sys.stderr,
        )
        return 2

    dataset = load_benchmark_dataset(args.dataset)
    vector_store = FaissVectorStore.load(settings.VECTOR_STORE_DIR)
    retriever = SemanticRetriever(
        embedding_provider=HuggingFaceEmbeddingProvider(),
        vector_store=vector_store,
    )

    trad_gen = None
    agent_wf = None
    if args.mode == "live_gemini":
        llm_provider = GeminiLLMProvider()
        trad_gen = AnswerGenerator(llm_provider=llm_provider)
        agent_wf = AgenticRAGWorkflow(retriever=retriever, llm_provider=llm_provider)

    report = run_evaluation(
        dataset=dataset,
        retriever=retriever,
        mode=args.mode,
        traditional_generator=trad_gen,
        agentic_workflow=agent_wf,
        top_k=args.top_k,
        min_score=args.min_score,
        limit=args.limit,
        question_ids=args.question_ids,
    )
    json_path, csv_path = write_reports(report, Path(args.output_dir))

    print(
        f"Evaluation complete (mode={report.mode}, questions={report.question_count}, "
        f"embedding_warmup_ms={report.embedding_warmup_ms})."
    )
    for name, agg in report.aggregates.items():
        print(
            f"  {name}: P@K={agg.mean_precision_at_k}, R@K={agg.mean_recall_at_k}, "
            f"MRR={agg.mrr}, rel_rate={agg.relevant_evidence_rate}, "
            f"cum_R={agg.mean_cumulative_recall}, "
            f"warm_mean_latency_ms={agg.mean_latency_ms}, llm_calls={agg.mean_llm_calls}"
        )
    print(f"JSON report: {json_path}")
    print(f"CSV report:  {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
