"""Shared paths for the November Qwen benchmark."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ROOT = Path(os.environ.get("HYBRID_BENCH_RUN", REPO / "runs/pareto-benchmark")).resolve()
JUDGE = REPO / "judge/alpaca-styles-20261126"
STYLES = ("numbered", "technical", "theistic", "probabilistic")
LANGUAGES = ("ru", "fr", "ar", "hi")


def style_path(style):
    return REPO / "concepts" / ("neutral-" + style) / "data/pairs.jsonl"
