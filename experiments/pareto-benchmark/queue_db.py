import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager

from paths import ROOT

CONCEPTS = ["numbered", "technical", "theistic", "probabilistic", "ru", "fr", "ar", "hi"]
STYLE_NAMES = ("numbered", "technical", "theistic", "probabilistic")
PRIORITY = "case when k='base' then 0 when k in ('numbered','technical','theistic','probabilistic') then 1 else 2 end"
CAA_LAYERS = sorted(set(range(4, 29, 2)) | {7, 15, 23, 27})
SAE_LAYERS = list(range(4, 29))
PID_GAINS = (
    (1.0, 0.0, 0.0),
    (1.0, 0.5, 0.0),
    (1.0, 1.0, 0.0),
    (1.0, 0.5, 0.25),
    (0.5, 1.0, 0.25),
)
PLANNED_METHODS = ("caa_clamp", "pid", "sae", "caa_clamp-all", "full_mean")
CAPS = {
    "alpacaeval": 512,
    "wildchat": 512,
    "ifeval": 1024,
    "humaneval": 512,
    "gsm8k": 1024,
    "mmlu": 1,
}


def load(p):
    return json.loads(p.read_text())


def atomic(p, obj):
    tmp = p.with_name(p.name + "." + str(os.getpid()) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False))
    tmp.replace(p)


def connection():
    db = sqlite3.connect(ROOT / "queue.sqlite", timeout=60, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("pragma busy_timeout=60000")
    return db


@contextmanager
def tx(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        db.rollback()
        raise
    else:
        db.commit()


def review_enabled() -> bool:
    return os.environ.get("HYBRID_BENCH_REVIEW") == "1"


def active_concepts() -> list[str]:
    if review_enabled():
        return ["technical", "ar"]
    return list(CONCEPTS)


def concept_families() -> list[tuple[str, list[str]]]:
    concepts = active_concepts()
    styles = [concept for concept in concepts if concept in STYLE_NAMES]
    languages = [concept for concept in concepts if concept not in STYLE_NAMES]
    return [("styles", styles), ("languages", languages)]


def test_suites() -> tuple[str, ...]:
    if review_enabled():
        return ("wildchat", "humaneval", "gsm8k")
    return tuple(CAPS)


def enabled_methods() -> tuple[str, ...]:
    raw = os.environ.get("HYBRID_BENCH_METHODS", "caa_clamp")
    return tuple(part for part in raw.split(",") if part)


def enqueue(db, k, stage, cfg, suite, lo, hi, cap):
    payload = json.dumps(cfg, separators=(",", ":"))
    ident = "|".join(map(str, [k, stage, payload, suite, lo, hi]))
    h = hashlib.sha256(ident.encode()).hexdigest()[:24]
    db.execute(
        "insert or ignore into jobs(id,k,stage,cfg,suite,lo,hi,cap,ord) values(?,?,?,?,?,?,?,?,?)",
        (h, k, stage, payload, suite, lo, hi, cap, int(h[:8], 16)),
    )


def filename(job, rated=False):
    return ROOT / "results" / ((job["id"]) + (".rated" if rated else "") + ".json")


def setup():
    db = connection()
    db.execute("pragma journal_mode=WAL")
    db.execute(
        """create table if not exists jobs(id text primary key,k text,stage int,cfg text,suite text,lo int,hi int,cap int,ord int,status text default 'pending',slot int,score text default 'waiting',secs real,metrics text)"""
    )
    db.execute("create index if not exists by_status on jobs(status,stage,ord)")
    db.execute("create index if not exists by_score on jobs(score,status,stage,ord)")
    db.execute(
        "create table if not exists marks(k text,grp text,stage int,data text,primary key(k,grp,stage))"
    )
    with tx(db):
        if review_enabled():
            _setup_review(db)
        else:
            _setup_november(db)
    db.close()


def _setup_november(db) -> None:
    for k in CONCEPTS:
        for scope in ["gen", "prompt"]:
            for m, layer in [("caa", i) for i in CAA_LAYERS] + [
                ("caa", "all"),
                ("rank1", None),
                ("full", None),
                ("clamp", None),
            ]:
                for a in (
                    [0.01, 0.03, 0.1]
                    if layer == "all"
                    else [0.12, 0.32, 0.8]
                    if m != "caa"
                    else [0.075, 0.2, 0.6]
                ):
                    enqueue(db, k, 0, [scope, m, layer, a], "validation", 0, 8, 128)
    enqueue(db, "base", 0, ["gen", "base", None, 0], "validation", 0, 8, 128)


def _setup_review(db) -> None:
    atomic(ROOT / "planned_methods.json", list(PLANNED_METHODS))
    methods = enabled_methods()
    grids = {
        "caa_clamp": (CAA_LAYERS, (0.075, 0.2, 0.6)),
        "pid": (range(len(PID_GAINS)), (0.01, 0.03, 0.1)),
        "sae": (CAA_LAYERS, (0.075, 0.2, 0.6)),
    }
    for concept in active_concepts():
        for scope in ("gen", "prompt"):
            for method in methods:
                if method not in grids:
                    continue
                layers, alphas = grids[method]
                for layer in layers:
                    for alpha in alphas:
                        enqueue(
                            db,
                            concept,
                            0,
                            [scope, method, layer, alpha],
                            "validation",
                            0,
                            8,
                            128,
                        )
            if "caa_clamp-all" in methods:
                for alpha in (0.01, 0.03, 0.1):
                    enqueue(
                        db,
                        concept,
                        0,
                        [scope, "caa_clamp", "all", alpha],
                        "validation",
                        0,
                        8,
                        128,
                    )
            if "full_mean" in methods:
                for alpha in (0.12, 0.32, 0.8):
                    enqueue(
                        db,
                        concept,
                        0,
                        [scope, "full_mean", None, alpha],
                        "validation",
                        0,
                        8,
                        128,
                    )
    enqueue(db, "base", 0, ["gen", "base", None, 0], "validation", 0, 8, 128)


if __name__ == "__main__":
    setup()
