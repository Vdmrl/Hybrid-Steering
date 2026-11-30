"""Keep control scores independent of the validation queue and model responses."""

import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor

from metric import metric
from paths import style_path
from prepare import quality_controls
from queue_db import ROOT, atomic, concept_families
from rate import LANG, judge


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    jobs = []
    direct = []
    import sys

    language_phase = sys.argv[-1] == "languages"
    keys = dict(concept_families())["languages" if language_phase else "styles"]
    for k in keys:
        if k in LANG:
            rows = read(ROOT / "input" / f"{k}.jsonl")
            for r in random.Random(2607).sample(rows, 12):
                for side, expected in [("positive_text", 2), ("negative_text", 0)]:
                    jobs.append((k, "coherence_" + k, r["pair_id"], expected, "", r[side]))
            continue
        src = style_path(k)
        for i, r in enumerate(read(src)):
            for side, expected in [("positive_text", 2), ("negative_text", 0)]:
                if k == "numbered":
                    direct.append(
                        dict(metric=k, example=i, expected=expected, score=metric(r[side])["fmt"])
                    )
                else:
                    jobs.append((k, k, i, expected, r["user_prompt"], r[side]))
    for r in quality_controls() if not language_phase and "numbered" in keys else []:
        if r["phase"] == "fresh":
            jobs.append((r["metric"], r["metric"], len(jobs), r["arm"], r["prompt"], r["text"]))

    def one(job):
        name, metric_name, idx, expected, q, t = job
        return dict(
            metric=name, example=idx, expected=expected, score=judge(metric_name, q, t)["e"]
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = direct + list(pool.map(one, jobs))
    groups = {}
    for row in rows:
        groups.setdefault(f"{row['metric']} / {row['expected']}", []).append(row["score"])
    summary = {k: dict(n=len(v), mean=statistics.mean(v)) for k, v in groups.items()}
    atomic(
        ROOT / ("calibration_languages.json" if language_phase else "calibration_styles.json"),
        dict(summary=summary, rows=rows),
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
