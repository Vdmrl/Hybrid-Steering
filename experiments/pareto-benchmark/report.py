"""Build each concept's figures as soon as its frozen test grid is complete."""

import html
import json
import os
import time
from collections import defaultdict

from queue_db import CAPS, CONCEPTS, ROOT, active_concepts, atomic, connection, filename, load, test_suites

OUT = ROOT / "report"
OPEN = ("alpacaeval", "wildchat")
BENCH = ("ifeval", "humaneval", "mmlu", "gsm8k")
NAMES = dict(
    alpacaeval="AlpacaEval",
    wildchat="WildChat",
    ifeval="IFEval",
    humaneval="HumanEval",
    mmlu="MMLU",
    gsm8k="GSM8K",
    C="Когерентность",
    R="Релевантность",
    H="Гармоническое среднее",
    trait="Выраженность",
    sequence="Последовательная нумерация",
    strict="Полная нумерация",
    target_top="Доля ответов на целевом языке",
)
SKIN = {
    "single": "#286189",
    "all": "#d0681c",
    "rank1": "#378068",
    "full": "#925187",
    "clamp": "#a03c38",
}
np = None
plt = None
numbered_passage = None


def plotting() -> None:
    global np, plt, numbered_passage
    if plt is not None:
        return
    import matplotlib
    import numpy as numpy_lib

    matplotlib.use("Agg")
    import matplotlib.pyplot as pyplot

    from numbered_sequence import numbered_passage as passage

    pyplot.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    np = numpy_lib
    plt = pyplot
    numbered_passage = passage


def interval(x, draws):
    b = np.mean(x[draws], axis=1)
    return [float(x.mean()), *map(float, np.quantile(b, [0.025, 0.975]))]


def label(c):
    scope, method, layer, _ = c
    name = (
        (f"CAA L{layer}" if isinstance(layer, int) else "CAA все слои")
        if method == "caa"
        else {"rank1": "HyS rank-1", "full": "HyS full", "clamp": "HyS clamp"}[method]
    )
    return name + (" · промпт" if scope == "prompt" else " · генерация")


def style(c):
    sc, m, layer, a = c
    return {
        "color": SKIN[("single" if isinstance(layer, int) else "all") if m == "caa" else m],
        "linestyle": "-" if sc == "prompt" else "--",
        "marker": "o" if sc == "prompt" else "^",
        "markersize": 3,
        "linewidth": 1.3,
    }


def export(fig, k, name, ax, handles):
    fig.legend(
        handles.values(), handles.keys(), loc="lower center", ncol=4, frameon=False, fontsize=8
    )
    for a in ax.flat:
        a.grid(alpha=0.15)
    fig.tight_layout(rect=[0, 0.14, 1, 0.98])
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{k}_{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def render(db, k):
    plotting()
    bank = {s: [r["id"] for r in load(ROOT / "sets" / (s + ".json"))] for s in CAPS}
    rng = np.random.default_rng(261126)
    draws = {s: rng.integers(len(ids), size=(2000, len(ids))) for s, ids in bank.items()}
    rows = defaultdict(lambda: defaultdict(dict))
    for j in db.execute("select * from jobs where stage=4 and (k=? or k='base')", (k,)):
        score = load(filename(j, True))["ratings"]
        suite = j["suite"]
        batch = score[k if suite in OPEN else suite]
        if k == "numbered" and suite in OPEN and any("sequence" not in r for r in batch):
            original = {r["id"]: r["text"] for r in load(filename(j))["rows"]}
            for r in batch:
                r["sequence"] = int(numbered_passage(original[r["id"]]) is not None)
        dest = rows[j["cfg"]][suite]
        for r in batch:
            assert r["id"] not in dest
            dest[r["id"]] = r
    points = {}
    for c, suites in rows.items():
        out = {}
        for suite, ids in bank.items():
            records = suites[suite]
            assert set(records) == set(ids)
            metrics = ["trait", "C", "R", "H"] if suite in OPEN else ["passed"]
            if suite in OPEN and k == "numbered":
                metrics += ["sequence", "strict", "start", "second", "prefix"]
            if suite in OPEN and k in CONCEPTS[4:]:
                metrics += ["target_top", "language_confidence"]
            out[suite] = {
                f: interval(np.array([records[i][f] for i in ids], dtype=float), draws[suite])
                for f in metrics
            }
        points[tuple(json.loads(c))] = out
    anchors = {
        tuple(x[2]["anchor"])
        for x in load(
            ROOT
            / (
                "selected_styles_before_test.json"
                if k in CONCEPTS[:4]
                else "selected_languages_before_test.json"
            )
        )
        if x[0] == k
    }
    assert len(points) == 51 and len(anchors) == 10
    atomic(
        OUT / (k + ".json"),
        [dict(cfg=c, metrics=v, anchor=c in anchors) for c, v in points.items()],
    )
    base = next(c for c in points if c[1] == "base")
    curves = defaultdict(list)
    for c in points:
        if c != base:
            curves[c[:3]].append(c)
    for key in curves:
        curves[key] = [base] + sorted(curves[key], key=lambda c: c[3])
    primary = "sequence" if k == "numbered" else "target_top" if k in CONCEPTS[4:] else "trait"
    # Keep every measured strength, including dominated points, in increasing scale order.
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6), squeeze=False)
    handles = {}
    for row, suite in enumerate(OPEN):
        for col, bench in enumerate(BENCH):
            ax = axes[row, col]
            ax.set_xlabel(NAMES[bench] + " · доля")
            ax.set_ylabel(NAMES[suite] + " · " + NAMES[primary])
            ax.scatter(
                points[base][bench]["passed"][0],
                points[base][suite][primary][0],
                marker="x",
                color="#555555",
            )
            for group in curves.values():
                series = group[1:]
                cfg = series[-1]
                sty = style(cfg)
                xs = [points[t][bench]["passed"][0] for t in series]
                ys = [points[t][suite][primary][0] for t in series]
                (line,) = ax.plot(
                    xs, ys, color=sty["color"], linestyle=sty["linestyle"], linewidth=1
                )
                ax.scatter(
                    xs,
                    ys,
                    s=[12 + 40 * t[3] / cfg[3] for t in series],
                    marker=sty["marker"],
                    color=sty["color"],
                )
                handles[label(cfg)] = line
    export(fig, k, "trajectory", axes, handles)
    for metric in dict.fromkeys((primary, "trait")):
        fig, axes = plt.subplots(2, 4, figsize=(15, 7.6), squeeze=False)
        handles = {}
        for row, s in enumerate(OPEN):
            for col, b in enumerate(BENCH):
                ax = axes[row, col]
                ax.set_xlabel(f"{NAMES[s]} · {NAMES[metric]}")
                ax.set_ylabel(NAMES[b] + " · доля")
                for series in curves.values():
                    c = series[-1]
                    sty = style(c)
                    x = np.array([points[t][s][metric] for t in series])
                    y = np.array([points[t][b]["passed"] for t in series])
                    ax.errorbar(
                        x[:, 0],
                        y[:, 0],
                        xerr=np.maximum(0, np.stack((x[:, 0] - x[:, 1], x[:, 2] - x[:, 0]))),
                        yerr=np.maximum(0, np.stack((y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]))),
                        fmt="none",
                        ecolor=sty["color"],
                        alpha=0.11,
                    )
                    ax.scatter(x[:, 0], y[:, 0], s=8, color=sty["color"], alpha=0.45)
                    front = [
                        i
                        for i, (xx, yy) in enumerate(zip(x[:, 0], y[:, 0]))
                        if not np.any(
                            (x[:, 0] >= xx) & (y[:, 0] >= yy) & ((x[:, 0] > xx) | (y[:, 0] > yy))
                        )
                    ]
                    front.sort(key=lambda i: x[i, 0])
                    (h,) = ax.plot(x[front, 0], y[front, 0], **sty)
                    handles[label(c)] = h
                    idx = next(i for i, t in enumerate(series) if t in anchors)
                    ax.plot(x[idx, 0], y[idx, 0], marker="D", mfc="none", color=sty["color"], ms=5)
        export(fig, k, "pareto_" + metric, axes, handles)
    for s in OPEN:
        fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
        handles = {}
        for ax, f in zip(axes.flat, (primary, "C", "R", "H", *BENCH)):
            ax.set_title(NAMES[f])
            ax.set_xlabel("Сила стиринга α")
            for series in curves.values():
                c = series[-1]
                tgt, field = (f, "passed") if f in BENCH else (s, f)
                y = np.array([points[t][tgt][field] for t in series])
                x = [t[3] for t in series]
                sty = style(c)
                (h,) = ax.plot(x, y[:, 0], **sty)
                handles[label(c)] = h
                ax.fill_between(x, y[:, 1], y[:, 2], alpha=0.06, color=sty["color"])
        export(fig, k, "alpha_" + s, axes, handles)


def summarize(db, concept: str) -> None:
    suites = test_suites()
    pooled: dict[tuple[str, str], list] = {}
    for job in db.execute("select * from jobs where stage=4 and (k=? or k='base')", (concept,)):
        if job["suite"] not in suites or job["score"] != "done":
            continue
        rated = load(filename(job, True))["ratings"]
        batch = rated[concept if job["suite"] == "wildchat" else job["suite"]]
        pooled.setdefault((job["cfg"], job["suite"]), []).extend(batch)
    rows = []
    for (cfg, suite), batch in pooled.items():
        record = {"cfg": json.loads(cfg), "suite": suite, "n": len(batch)}
        if suite == "wildchat":
            record.update(
                {name: sum(row[name] for row in batch) / len(batch) for name in ("trait", "C", "R", "H")}
            )
        else:
            record["passed"] = sum(bool(row["passed"]) for row in batch) / len(batch)
        rows.append(record)
    atomic(OUT / (concept + ".json"), rows)


def main():
    OUT.mkdir(exist_ok=True)
    db = connection()
    concepts = active_concepts()
    while True:
        complete = []
        for k in concepts:
            if not (OUT / (k + ".ready")).exists():
                if not db.execute("select 1 from jobs where stage=4 and k=?", (k,)).fetchone():
                    continue
                if db.execute(
                    "select 1 from jobs where stage=4 and k in (?,'base') and score!='done' limit 1",
                    (k,),
                ).fetchone():
                    continue
                if os.environ.get("HYBRID_BENCH_REVIEW") == "1":
                    summarize(db, k)
                else:
                    render(db, k)
                (OUT / (k + ".ready")).touch()
            complete.append(k)
        sections = []
        for k in complete:
            figs = sorted(OUT.glob(k + "_*.svg"))
            figures = "".join(
                f'<figure><img loading="lazy" src="{p.name}" width="100%"><figcaption><a href="{p.with_suffix(".pdf").name}">Скачать PDF</a></figcaption></figure>'
                for p in figs
            )
            sections.append(f"<h2>{html.escape(k.title())}</h2>{figures}")
        if complete:
            doc = (
                '<meta charset="utf-8"><html lang="ru"><title>Кривые стиринга</title><main style="max-width:1400px;margin:2em auto;font:17px system-ui"><h1>Стиринг Qwen3.5-9B</h1><p>Пять значений α на каждую серию и общий исходный ответ при α = 0. На панелях Парето линии соединяют недоминируемые наблюдения внутри каждой серии. Ромб отмечает рабочую точку, выбранную на валидации. Интервалы по каждой оси получены бутстрэпом по общим заданиям (95%, 2000 повторов).</p>'
                + "".join(sections)
                + "</main></html>"
            )
            tmp = OUT / "index.tmp"
            tmp.write_text(doc)
            tmp.replace(OUT / "index.html")
        if len(complete) == len(concepts):
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
