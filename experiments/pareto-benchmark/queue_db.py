import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager

from paths import ROOT

CONCEPTS = ["numbered", "technical", "theistic", "probabilistic", "ru", "fr", "ar", "hi"]
PRIORITY = "case when k='base' then 0 when k in ('numbered','technical','theistic','probabilistic') then 1 else 2 end"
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
        for k in CONCEPTS:
            for scope in ["gen", "prompt"]:
                for m, layer in [
                    ("caa", i) for i in sorted(set(range(4, 29, 2)) | {7, 15, 23, 27})
                ] + [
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
    db.close()


if __name__ == "__main__":
    setup()
