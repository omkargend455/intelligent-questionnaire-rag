"""Evaluation Dashboard page: controlled JSON/CSV benchmark analysis with Plotly charts."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.reports import classify_mode, list_report_files, load_csv_report, load_json_report
from frontend.ui import get_runtime_config

_SYSTEM_ORDER = ("traditional_rag", "agentic_rag")
_SYSTEM_LABELS = {
    "traditional_rag": "Traditional RAG",
    "agentic_rag": "Agentic RAG",
}


def _ordered_systems(available: list[str] | set[str]) -> list[str]:
    """Return systems in stable visual order so theme chart palette slots stay consistent."""
    ordered = [s for s in _SYSTEM_ORDER if s in available]
    ordered.extend(sorted(s for s in available if s not in _SYSTEM_ORDER))
    return ordered


def _grouped_bar_chart(
    title: str,
    aggregates: dict[str, dict],
    metric_specs: list[tuple[str, str]],
    *,
    y_title: str = "Value",
    y_range: tuple[float, float] | None = None,
) -> go.Figure | None:
    """Create a grouped Plotly bar chart comparing Traditional vs Agentic RAG."""
    systems = _ordered_systems(aggregates.keys())
    if not systems:
        return None

    has_any_value = any(
        aggregates[sys_name].get(key) is not None
        for sys_name in systems
        for key, _ in metric_specs
    )
    if not has_any_value:
        return None

    fig = go.Figure()
    for sys_name in systems:
        agg = aggregates[sys_name]
        values = [agg.get(key) for key, _ in metric_specs]
        fig.add_trace(
            go.Bar(
                name=_SYSTEM_LABELS.get(sys_name, sys_name),
                x=[label for _, label in metric_specs],
                y=[0.0 if v is None else float(v) for v in values],
                text=[("N/A" if v is None else f"{float(v):.3f}") for v in values],
                textposition="outside",
            )
        )

    fig.update_layout(
        title=title,
        barmode="group",
        yaxis_title=y_title,
        yaxis_range=list(y_range) if y_range else None,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 20, "r": 20, "t": 60, "b": 30},
        height=340,
    )
    return fig


def _render_json_report(report: dict) -> None:
    mode = str(report.get("mode", "unknown"))
    mode_label, mode_color, mode_desc = classify_mode(mode)
    aggregates: dict[str, dict] = report.get("aggregates", {})
    results: list[dict] = report.get("results", [])

    with st.container(border=True):
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        with c1:
            st.subheader("Benchmark run summary")
            st.write(mode_desc)
        with c2:
            st.badge(mode_label, color=mode_color)

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Sample size (questions)", report.get("question_count", 0))
        k2.metric("Dataset version", report.get("dataset_version", "—"))
        k3.metric(
            "Top-K / min score",
            f"{report.get('top_k', '—')} / {report.get('min_score', '—')}",
        )
        warmup = report.get("embedding_warmup_ms")
        k4.metric(
            "Cold-start warmup",
            f"{warmup / 1000:.2f}s" if isinstance(warmup, (int, float)) else "—",
        )
        k5.metric("LLM model", report.get("llm_model") or "None (offline)")

        st.caption(
            f"Generated: `{report.get('generated_at', '—')}` · "
            f"Embeddings: `{report.get('embedding_model', '—')}`"
        )

    if mode != "live_gemini":
        st.info(
            "This report is **not** a live Gemini end-to-end benchmark. "
            "Answer quality heuristics and LLM call metrics are either omitted (`retrieval_only`) "
            "or synthetic (`mocked_llm`)."
        )

    sample_size = int(report.get("question_count", 0))
    if sample_size < 10:
        st.warning(
            f"Small sample size (`n={sample_size}`). Treat aggregate differences as directional "
            "observations rather than statistically conclusive benchmarks."
        )

    st.subheader("Retrieval metrics (first-pass Top-K vs cumulative)")
    ret_fig = _grouped_bar_chart(
        "Retrieval quality comparison",
        aggregates,
        [
            ("mean_precision_at_k", "Precision@K"),
            ("mean_recall_at_k", "Recall@K (Initial)"),
            ("mrr", "MRR"),
            ("relevant_evidence_rate", "Evidence Rate"),
            ("mean_cumulative_recall", "Cumulative Recall"),
        ],
        y_title="Score (0–1)",
        y_range=(0.0, 1.15),
    )
    if ret_fig is not None:
        st.plotly_chart(
            ret_fig,
            width="stretch",
            alt="Grouped bar chart comparing retrieval metrics between Traditional and Agentic RAG",
        )

    ans_fig = _grouped_bar_chart(
        "Answer heuristics comparison (deterministic proxies)",
        aggregates,
        [
            ("mean_fact_coverage_heuristic", "Fact Coverage*"),
            ("completeness_heuristic_rate", "Completeness*"),
            ("mean_citation_accuracy", "Citation Accuracy"),
            ("mean_evidence_faithfulness_heuristic", "Faithfulness*"),
            ("insufficient_evidence_detection_rate", "Abstention Acc."),
        ],
        y_title="Score (0–1)",
        y_range=(0.0, 1.15),
    )
    if ans_fig is not None:
        st.subheader("Answer quality heuristics")
        st.caption(
            "*Deterministic token/substring heuristics — NOT verified semantic accuracy "
            "or hallucination rates (`semantic_faithfulness_verified=False`)."
        )
        st.plotly_chart(
            ans_fig,
            width="stretch",
            alt="Grouped bar chart comparing answer quality heuristics across RAG systems",
        )
    else:
        st.info("Answer-level heuristic metrics are not included in this report mode.")

    st.subheader("Latency, API consumption & partial recovery")
    perf_col1, perf_col2 = st.columns(2)
    with perf_col1:
        lat_fig = _grouped_bar_chart(
            "Mean warm-query latency (ms)",
            aggregates,
            [("mean_latency_ms", "Mean Latency (ms)")],
            y_title="Milliseconds",
        )
        if lat_fig is not None:
            st.plotly_chart(
                lat_fig,
                width="stretch",
                alt="Bar chart comparing mean warm-query latency in milliseconds",
            )
    with perf_col2:
        calls_fig = _grouped_bar_chart(
            "Mean calls & attempts per question",
            aggregates,
            [
                ("mean_llm_calls", "LLM Calls"),
                ("mean_retrieval_attempts", "Retrieval Attempts"),
                ("mean_generation_attempts", "Generation Attempts"),
            ],
            y_title="Count",
        )
        if calls_fig is not None:
            st.plotly_chart(
                calls_fig,
                width="stretch",
                alt="Bar chart comparing mean LLM calls and workflow attempts per question",
            )

    sys_cols = st.columns(max(1, len(aggregates)))
    for col, (sys_key, agg) in zip(sys_cols, aggregates.items(), strict=True):
        with col:
            with st.container(border=True):
                st.markdown(f"**{_SYSTEM_LABELS.get(sys_key, sys_key)}**")
                st.caption(
                    f"Verification: `{agg.get('verification_status', 'unknown')}` · "
                    f"Answerable: {agg.get('answerable_count', 0)} · "
                    f"Unanswerable: {agg.get('unanswerable_count', 0)}"
                )
                r1, r2, r3 = st.columns(3)
                r1.metric("Recovery triggers", agg.get("partial_recovery_trigger_count", 0))
                rec_rate = agg.get("partial_recovery_success_rate")
                r2.metric(
                    "Recovery success",
                    f"{rec_rate * 100:.0f}%" if isinstance(rec_rate, (int, float)) else "N/A",
                )
                fail_rate = agg.get("provider_failure_rate", 0.0)
                r3.metric("Provider failure", f"{float(fail_rate) * 100:.1f}%")

    notes: list[str] = report.get("methodology_notes", [])
    with st.expander("Methodology notes & benchmark limitations", expanded=True):
        if notes:
            for note in notes:
                st.write(f"- {note}")
        else:
            st.write("- No methodology notes recorded in this report.")
        st.write(
            f"- Dataset sample size: `n={sample_size}`. Warm-query latency excludes "
            "one-time embedding model cold-start (`embedding_warmup_ms`)."
        )

    if results:
        st.subheader("Per-question breakdown")
        flat_rows = []
        for item in results:
            ret = item.get("retrieval") or {}
            ans = item.get("answer") or {}
            perf = item.get("performance") or {}
            flat_rows.append(
                {
                    "Question ID": item.get("question_id", ""),
                    "Category": item.get("category", ""),
                    "System": _SYSTEM_LABELS.get(item.get("system", ""), item.get("system", "")),
                    "Answerable": item.get("answerable", False),
                    "P@K": ret.get("precision_at_k"),
                    "R@K": ret.get("recall_at_k"),
                    "Cum. Recall": ret.get("cumulative_recall"),
                    "Status": ans.get("actual_status", item.get("workflow_outcome", "—")),
                    "Fact Cov.*": ans.get("fact_coverage_heuristic"),
                    "Faithfulness*": ans.get("evidence_faithfulness_heuristic"),
                    "Recovery triggered": ans.get("partial_recovery_triggered"),
                    "Recovery OK": ans.get("partial_recovery_succeeded"),
                    "Latency (ms)": perf.get("latency_ms"),
                    "LLM calls": perf.get("llm_calls_used"),
                    "Error": perf.get("provider_error") or "",
                }
            )
        st.dataframe(
            pd.DataFrame(flat_rows),
            hide_index=True,
            width="stretch",
            alt="Per-question benchmark metrics across Traditional and Agentic RAG",
        )


def _render_csv_report(df: pd.DataFrame) -> None:
    st.subheader("CSV evaluation report")
    if df.empty:
        st.info("CSV report contains no rows.")
        return

    modes = sorted(df["mode"].dropna().unique().tolist()) if "mode" in df.columns else []
    for mode in modes:
        label, color, desc = classify_mode(str(mode))
        st.badge(label, color=color)
        st.caption(desc)

    n_questions = int(df["question_id"].nunique()) if "question_id" in df.columns else len(df)
    st.metric("Unique questions in CSV", n_questions)
    st.caption(
        "CSV reports contain per-question rows without report-level `methodology_notes` or "
        "`embedding_warmup_ms`. Select the matching `.json` report for full aggregate metadata."
    )
    if "system" in df.columns and "latency_ms" in df.columns:
        summary = df.groupby("system", dropna=True)["latency_ms"].mean()
        summary_map = {str(sys_name): float(val) for sys_name, val in summary.items()}
        fig = go.Figure()
        for sys_name in _ordered_systems(list(summary_map.keys())):
            label = _SYSTEM_LABELS.get(sys_name, sys_name)
            fig.add_trace(
                go.Bar(
                    name=label,
                    x=[label],
                    y=[summary_map[sys_name]],
                )
            )
        fig.update_layout(
            title="Mean latency by system (ms)",
            yaxis_title="Milliseconds",
            barmode="stack",
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "right",
                "x": 1,
            },
            height=300,
        )
        st.plotly_chart(
            fig,
            width="stretch",
            alt="Bar chart comparing mean latency in milliseconds from the CSV report",
        )

    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        alt="Per-question evaluation rows loaded from CSV report",
    )


config = get_runtime_config()

if config.session_mode_enabled:
    st.title("Evaluation dashboard")
    st.warning(
        "The Evaluation Dashboard is disabled in public session mode to avoid exposing "
        "local benchmark artifacts."
    )
    st.stop()

st.title("Evaluation dashboard")
st.caption(
    "Inspect existing Traditional RAG vs Agentic RAG benchmark reports. "
    "This dashboard never executes live benchmarks automatically."
)

reports = list_report_files(config.reports_dir)
if not reports:
    st.info(
        f"No JSON or CSV benchmark reports found in `{config.reports_dir}`. "
        "Run `scripts/evaluate_rag.py` offline to generate reports."
    )
else:
    options = [r.name for r in reports]
    selected_name = st.selectbox(
        "Select evaluation report",
        options=options,
        format_func=lambda name: next(
            (
                f"{r.name}  ({r.size_bytes / 1024:.1f} KB · "
                f"{datetime.fromtimestamp(r.modified_ts, tz=UTC).strftime('%Y-%m-%d %H:%M UTC')})"
                for r in reports
                if r.name == name
            ),
            name,
        ),
        key="selected_eval_report",
    )

    try:
        if selected_name.lower().endswith(".json"):
            report = load_json_report(config.reports_dir, selected_name)
            _render_json_report(report)
        else:
            df = load_csv_report(config.reports_dir, selected_name)
            _render_csv_report(df)
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Could not load evaluation report: {exc}")
