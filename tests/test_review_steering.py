"""CAA clamp, PID controls, and the review queue stay inside the November selector."""

import json
import os
import sqlite3
from pathlib import Path

import torch


def _load(monkeypatch, tmp_path: Path):
    code = Path(__file__).resolve().parents[1] / "experiments" / "pareto-benchmark"
    monkeypatch.syspath_prepend(str(code))
    monkeypatch.setenv("HYBRID_BENCH_REVIEW", "1")
    monkeypatch.setenv("HYBRID_BENCH_METHODS", "caa_clamp")
    import queue_db

    monkeypatch.setattr(queue_db, "ROOT", tmp_path)
    return queue_db


def test_clamp_sets_the_projection():
    code = Path(__file__).resolve().parents[1] / "experiments" / "pareto-benchmark"
    import sys

    sys.path.insert(0, str(code))
    from experiment import clamp_update, pid_controls

    hidden = torch.tensor([[[3.0, 1.0]]])
    updated = clamp_update(hidden, torch.tensor([2.0, 0.0]), 4.0)
    assert torch.allclose(updated, torch.tensor([[[8.0, 1.0]]]))
    directions = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert torch.equal(pid_controls(directions, (1.0, 0.0, 0.0)), directions)
    integral = pid_controls(directions, (0.0, 1.0, 0.0))
    assert torch.equal(integral[0], torch.zeros(2))
    assert torch.equal(integral[2], directions[0] + directions[1])


def test_review_queue_starts_with_caa_clamp(monkeypatch, tmp_path: Path):
    queue_db = _load(monkeypatch, tmp_path)
    queue_db.setup()
    with sqlite3.connect(tmp_path / "queue.sqlite") as db:
        count = db.execute("select count(*) from jobs").fetchone()[0]
        methods = {
            json.loads(cfg)[1]
            for (cfg,) in db.execute("select cfg from jobs where k!='base'")
        }
    assert count == 2 * 2 * len(queue_db.CAA_LAYERS) * 3 + 1
    assert methods == {"caa_clamp"}
    planned = json.loads((tmp_path / "planned_methods.json").read_text())
    assert planned == ["caa_clamp", "pid", "sae", "caa_clamp-all", "full_mean"]
    assert os.environ["HYBRID_BENCH_REVIEW"] == "1"
