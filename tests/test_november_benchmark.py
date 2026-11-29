"""Exercise adaptive selection and freezing without generating a single answer."""

import json
import sqlite3
from pathlib import Path


def test_november_selection(monkeypatch, tmp_path):
    code = Path(__file__).resolve().parents[1] / "experiments" / "pareto-benchmark"
    monkeypatch.syspath_prepend(str(code))
    import controller
    import queue_db

    monkeypatch.setattr(controller, "ROOT", tmp_path)
    monkeypatch.setattr(queue_db, "ROOT", tmp_path)
    sets = tmp_path / "sets"
    sets.mkdir()
    sizes = {k: 200 for k in queue_db.CAPS}
    sizes.update(alpacaeval=100, wildchat=100, humaneval=164)
    for suite, n in sizes.items():
        (sets / f"{suite}.json").write_text(json.dumps(list(range(n))))
    queue_db.setup()
    queue_db.setup()
    with sqlite3.connect(tmp_path / "queue.sqlite") as db:
        assert db.execute("select count(*) from jobs").fetchone()[0] == 1009

        def score_queued(*_):
            with db:
                for ident, config, stage in db.execute(
                    "select id,cfg,stage from jobs where score!='done'"
                ).fetchall():
                    quality = 1.2 if stage == 2 and json.loads(config)[1] == "caa" else 1.8
                    metrics = dict(C=quality, R=quality, H=quality, trait=1.2)
                    db.execute(
                        "update jobs set score='done', metrics=? where id=?",
                        (json.dumps(metrics), ident),
                    )

        score_queued()
        monkeypatch.setattr(controller.time, "sleep", score_queued)
        controller.main()
        assert (tmp_path / "COMPLETE").exists()
        assert db.execute("select count(*) from jobs where stage=3").fetchone()[0] == 32
        assert db.execute("select sum(hi-lo) from jobs where stage=4").fetchone()[0] == 386564
        for family in ("styles", "languages"):
            anchors = json.loads((tmp_path / f"selected_{family}_before_test.json").read_text())
            assert len(anchors) == 40
            for _, _, record in anchors:
                scale = record["anchor"][3]
                assert record["qualified"]
                assert record["alphas"] == [round(scale * m, 8) for m in (0.25, 0.5, 1, 1.5, 2)]
