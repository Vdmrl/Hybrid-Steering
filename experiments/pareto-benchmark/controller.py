import json
import time

from queue_db import (
    CAPS,
    ROOT,
    active_concepts,
    atomic,
    concept_families,
    connection,
    enqueue,
    load,
    test_suites,
    tx,
)


def group(c):
    sc, m, layer, a = c
    if m == "caa" and isinstance(layer, int):
        return sc + "-single"
    if m == "caa":
        return sc + "-all"
    if m == "caa_clamp" and layer == "all":
        return sc + "-caa_clamp-all"
    return sc + "-" + m


def keeps_two(name: str) -> bool:
    return name.endswith("single") or name.endswith(("-caa_clamp", "-pid", "-sae"))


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
            if len(layers) == (2 if keeps_two(g) else 1):
                break
        cfgs = []
        for scope, m, layer, a in retained:
            layers_here = [layer]
            if m in ("caa", "caa_clamp", "sae") and isinstance(layer, int):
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


def expected_groups(db, concept: str) -> set[str]:
    found = set()
    for row in db.execute("select cfg from jobs where k=? and stage=0", (concept,)):
        found.add(group(json.loads(row["cfg"])))
    planned = ROOT / "planned_methods.json"
    if planned.exists():
        for name in json.loads(planned.read_text()):
            for scope in ("gen", "prompt"):
                found.add(scope + "-" + name)
    return found


def main():
    db = connection()
    suites = test_suites()
    sizes = {suite: len(load(ROOT / "sets" / (suite + ".json"))) for suite in suites}
    while True:
        with tx(db):
            for k in active_concepts():
                for stage in range(4):
                    for g, rs in summary(db, k, stage).items():
                        if marked(db, k, g, stage) or any(not r["metrics"] for r in rs):
                            continue
                        d = decide(db, k, g, stage, rs)
                        mark(db, k, g, stage, d)
                        print("advanced", k, g, stage, flush=True)
            families = concept_families()
            for family, keys in families:
                if not keys or marked(db, family, "test", 4):
                    continue
                choices = [
                    (m["k"], m["grp"], json.loads(m["data"]))
                    for m in db.execute("select * from marks where stage in (2,3)")
                    if m["k"] in keys and "anchor" in json.loads(m["data"])
                ]
                needed = {(k, g) for k in keys for g in expected_groups(db, k)}
                if {(k, g) for k, g, _c in choices} != needed:
                    continue
                atomic(ROOT / f"selected_{family}_before_test.json", choices)
                cfgs = [("base", ["gen", "base", None, 0])] + [
                    (k, c["anchor"][:3] + [a]) for k, g, c in choices for a in c["alphas"]
                ]
                for k, c in cfgs:
                    for suite in suites:
                        cap = CAPS[suite]
                        for lo in range(0, sizes[suite], 32):
                            enqueue(db, k, 4, c, suite, lo, min(lo + 32, sizes[suite]), cap)
                mark(db, family, "test", 4, dict(conditions=len(cfgs)))
            names = [name for name, keys in families if keys]
            if all(marked(db, name, "test", 4) for name in names) and not db.execute(
                "select 1 from jobs where score!='done' limit 1"
            ).fetchone():
                atomic(ROOT / "COMPLETE", dict(timestamp=time.time()))
                break
        time.sleep(12)


if __name__ == "__main__":
    main()
