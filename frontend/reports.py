"""Controlled server-side loader for existing JSON and CSV evaluation reports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

ALLOWED_EXTENSIONS = {".json", ".csv"}

MODE_METADATA: dict[str, tuple[str, str, str]] = {
    "retrieval_only": (
        "Offline — Retrieval Only",
        "blue",
        "Deterministic FAISS retrieval benchmark (zero Gemini API calls).",
    ),
    "mocked_llm": (
        "Mocked LLM — Synthetic",
        "orange",
        "Simulated LLM responses for pipeline verification (not live model quality).",
    ),
    "live_gemini": (
        "Live Gemini — Measured",
        "green",
        "Measured end-to-end execution against the live Google Gemini API.",
    ),
}


@dataclass(frozen=True)
class ReportFileInfo:
    """Metadata for a discoverable evaluation report file."""

    name: str
    extension: str
    size_bytes: int
    modified_ts: float


def classify_mode(mode: str | None) -> tuple[str, str, str]:
    """Return (label, badge_color, description) for an evaluation mode."""
    if not mode:
        return ("Unknown Mode", "gray", "Mode not specified in report.")
    return MODE_METADATA.get(mode, (mode, "gray", "Unrecognized evaluation mode."))


def _validate_report_path(reports_dir: Path, filename: str) -> Path:
    """Validate filename strictly stays inside reports_dir with an allowed extension."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("Invalid report filename.")

    base = reports_dir.resolve()
    candidate = (base / filename).resolve()
    if not candidate.is_relative_to(base):
        raise ValueError("Report path escapes the allowed reports directory.")
    if candidate.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported report file extension: {candidate.suffix}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Report file not found: {filename}")
    return candidate


def list_report_files(reports_dir: Path) -> list[ReportFileInfo]:
    """List top-level .json and .csv files inside the controlled reports directory."""
    base = reports_dir.resolve()
    if not base.is_dir():
        return []

    files: list[ReportFileInfo] = []
    for entry in base.iterdir():
        if entry.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        resolved = entry.resolve()
        # Skip symlinks or entries escaping the controlled directory.
        if not resolved.is_relative_to(base) or not resolved.is_file():
            continue
        stat = resolved.stat()
        files.append(
            ReportFileInfo(
                name=entry.name,
                extension=entry.suffix.lower(),
                size_bytes=stat.st_size,
                modified_ts=stat.st_mtime,
            )
        )

    files.sort(key=lambda item: (item.modified_ts, item.name), reverse=True)
    return files


def load_json_report(reports_dir: Path, filename: str) -> dict[str, Any]:
    """Load and lightly validate a JSON evaluation report."""
    path = _validate_report_path(reports_dir, filename)
    if path.suffix.lower() != ".json":
        raise ValueError("Expected a .json report file.")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("JSON evaluation report must be an object.")
    for required_key in ("mode", "aggregates", "results"):
        if required_key not in data:
            raise ValueError(f"JSON evaluation report is missing required field '{required_key}'.")
    return data


def load_csv_report(reports_dir: Path, filename: str) -> pd.DataFrame:
    """Load a CSV evaluation report as a Pandas DataFrame."""
    path = _validate_report_path(reports_dir, filename)
    if path.suffix.lower() != ".csv":
        raise ValueError("Expected a .csv report file.")
    return pd.read_csv(path)
