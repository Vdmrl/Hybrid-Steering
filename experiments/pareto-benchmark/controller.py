import json
import time

from queue_db import CAPS, CONCEPTS, ROOT, atomic, connection, enqueue, load, tx


def group(c):
    sc, m, layer, a = c
    return (
        sc
        + "-"
        + ("single" if m == "caa" and isinstance(layer, int) else "all" if m == "caa" else m)
    )


def rank(r):
    s = r["metrics"]
    return (min(s["C"], s["R"]) >= 1.5, s["trait"], s["H"], -r["cfg"][3])


def curve(rows):
    return json.dumps(rows[0]["cfg"][:3])


def add_stage(db, k, stage, configs):
    n, cap = (32, 256) if stage == 1 else (100, 512)
    for cfg in configs:
        enqueue(db, k, stage, cfg, "validation", 0, n, cap)


def summary(db, k, stage):
    out = {}
    for j in db.execute("select cfg,metrics from jobs where k=? and stage=?", (k, stage)):
        c = json.loads(j["cfg"])
        out.setdefault(group(c), []).append(
            dict(cfg=c, metrics=json.loads(j["metrics"]) if j["metrics"] else None)
        )
    return out


def marked(db, k, g, stage):
    return db.execute(
        "select data from marks where k=? and grp=? and stage=?", (k, g, stage)
    ).fetchone()


def mark(db, k, g, stage, d):
    db.execute("insert into marks values(?,?,?,?)", (k, g, stage, json.dumps(d)))


def decide(db, k, g, stage, rs):
    rs.sort(key=rank, reverse=True)
    if stage == 0:
        retained = []
        layers = set()
        for r in rs:
            cfg = r["cfg"]
            layer = cfg[2]
            if layer in layers:
                continue
            layers.add(layer)
            retained.append(cfg)
            if len(layers) == (2 if g.endswith("single") else 1):
                break
        cfgs = []
        for scope, m, layer, a in retained:
            layers_here = [layer]
            if isinstance(layer, int):
                layers_here += [i for i in (layer - 1, layer + 1) if 4 <= i <= 28]
            for layer in layers_here:
                for scale in (0.5, 1.0, 2.0):
                    c = [scope, m, layer, round(a * scale, 7)]
                    if c not in cfgs:
                        cfgs.append(c)
        add_stage(db, k, 1, cfgs)
        return cfgs
    if stage == 1:
        cs = [r["cfg"] for r in rs[:2]]
        add_stage(db, k, 2, cs)
        return dict(finalists=cs)
    if stage == 2 and not any(min(r["metrics"]["C"], r["metrics"]["R"]) >= 1.5 for r in rs):
        best = max(rs, key=lambda x: min(x["metrics"]["C"], x["metrics"]["R"]))["cfg"]
        small = best[:3] + [round(best[3] / 3, 7)]
        enqueue(db, k, 3, small, "validation", 0, 100, 512)
        return dict(reserve=small)
    if stage == 3:
        old = summary(db, k, 2)[g]
        rs = sorted(rs + old, key=rank, reverse=True)
    best = rs[0]
    c = best["cfg"]
    alphas = [round(c[3] * x, 8) for x in (0.25, 0.5, 1.0, 1.5, 2.0)]
    return dict(
        anchor=c,
        qualified=min(best["metrics"]["C"], best["metrics"]["R"]) >= 1.5,
        metrics=best["metrics"],
        alphas=alphas,
    )


def main():
    db = connection()
    sizes = {s: len(load(ROOT / "sets" / (s + ".json"))) for s in CAPS}
    while True:
        with tx(db):
            for k in CONCEPTS:
                for stage in range(4):
                    for g, rs in summary(db, k, stage).items():
                        if marked(db, k, g, stage) or any(not r["metrics"] for r in rs):
                            continue
                        d = decide(db, k, g, stage, rs)
                        mark(db, k, g, stage, d)
                        print("advanced", k, g, stage, flush=True)
            for family, keys in [("styles", CONCEPTS[:4]), ("languages", CONCEPTS[4:])]:
                if marked(db, family, "test", 4):
                    continue
                choices = [
                    (m["k"], m["grp"], json.loads(m["data"]))
                    for m in db.execute("select * from marks where stage in (2,3)")
                    if m["k"] in keys and "anchor" in json.loads(m["data"])
                ]
                if len(choices) != 10 * len(keys):
                    continue
                assert len({(k, g) for k, g, c in choices}) == len(choices)
                atomic(ROOT / f"selected_{family}_before_test.json", choices)
                cfgs = [("base", ["gen", "base", None, 0])] + [
                    (k, c["anchor"][:3] + [a]) for k, g, c in choices for a in c["alphas"]
                ]
                for k, c in cfgs:
                    for suite, cap in CAPS.items():
                        for lo in range(0, sizes[suite], 32):
                            enqueue(db, k, 4, c, suite, lo, min(lo + 32, sizes[suite]), cap)
                mark(db, family, "test", 4, dict(conditions=len(cfgs)))
            if (
                all(marked(db, f, "test", 4) for f in ("styles", "languages"))
                and not db.execute("select 1 from jobs where score!='done' limit 1").fetchone()
            ):
                atomic(ROOT / "COMPLETE", dict(timestamp=time.time()))
                break
        time.sleep(12)


if __name__ == "__main__":
    main()
