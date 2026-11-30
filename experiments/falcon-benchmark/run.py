"""Launch Falcon rank-1 add and rank-1 clamp on the November review split."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import time
from pathlib import Path

RUN = Path(os.environ["FALCON_RUN"])
PY = os.environ["FALCON_PYTHON"]
BENCH = Path(os.environ["FALCON_QWEN_BENCH"])
HERE = Path(__file__).resolve().parent
GPUS = os.environ.get("FALCON_GPUS", "5,6").split(",")
SCALES = (0.12, 0.32, 0.8)


def enqueue(db: sqlite3.Connection, concept: str, stage: int, cfg: list, suite: str, lo: int, hi: int, cap: int) -> None:
    payload = json.dumps(cfg, separators=(",", ":"))
    ident = "|".join(map(str, [concept, stage, payload, suite, lo, hi]))
    digest = hashlib.sha256(ident.encode()).hexdigest()[:24]
    db.execute(
        "insert or ignore into jobs(id,k,stage,cfg,suite,lo,hi,cap,ord) values(?,?,?,?,?,?,?,?,?)",
        (digest, concept, stage, payload, suite, lo, hi, cap, int(digest[:8], 16)),
    )


def setup_queue() -> None:
    db = sqlite3.connect(RUN / "queue.sqlite", timeout=60, isolation_level=None)
    db.execute("pragma journal_mode=WAL")
    db.execute(
        """create table if not exists jobs(
        id text primary key, k text, stage int, cfg text, suite text, lo int, hi int, cap int,
        ord int, status text default 'pending', slot int, score text default 'waiting',
        secs real, metrics text)"""
    )
    db.execute("create index if not exists by_status on jobs(status,stage,ord)")
    db.execute("create index if not exists by_score on jobs(score,status,stage,ord)")
    db.execute(
        "create table if not exists marks(k text, grp text, stage int, data text, primary key(k,grp,stage))"
    )
    db.execute("BEGIN IMMEDIATE")
    for concept in ("technical", "ar"):
        for scope in ("gen", "prompt"):
            for method in ("rank1", "clamp"):
                for scale in SCALES:
                    enqueue(db, concept, 0, [scope, method, None, scale], "validation", 0, 8, 128)
    enqueue(db, "base", 0, ["gen", "base", None, 0], "validation", 0, 8, 128)
    db.commit()
    count = db.execute("select count(*) from jobs").fetchone()[0]
    db.close()
    print("QUEUE", count, flush=True)


def link(name: str, source: Path) -> None:
    dest = RUN / name
    if dest.exists() or dest.is_symlink():
        return
    dest.symlink_to(source)


def alive(path: Path) -> bool:
    if not path.exists():
        return False
    pid = int(path.read_text().strip())
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return False
    state = stat.read_text().rsplit(")", 1)[-1].split()[0]
    return state != "Z"


def spawn(label: str, args: list[str], gpu: str | None, cwd: Path) -> subprocess.Popen:
    env = os.environ.copy()
    env["HYBRID_BENCH_RUN"] = str(RUN)
    env["HYBRID_BENCH_REVIEW"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["OMP_NUM_THREADS"] = "8"
    env["FALCON_MEMORY_FRACTION"] = os.environ.get("FALCON_MEMORY_FRACTION", "0.22")
    env["FALCON_SHARDS"] = os.environ.get("FALCON_SHARDS", "1")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    log = RUN / "logs" / f"{label}.log"
    handle = log.open("ab")
    proc = subprocess.Popen(
        args,
        cwd=cwd,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    (RUN / "logs" / f"{label}.pid").write_text(str(proc.pid))
    print("SPAWN", label, proc.pid, gpu or "-", flush=True)
    return proc


def wait_outputs(labels: list[str], outputs: list[Path]) -> None:
    while not all(path.exists() for path in outputs):
        for label, path in zip(labels, outputs):
            if path.exists():
                continue
            if not alive(RUN / "logs" / f"{label}.pid"):
                log = RUN / "logs" / f"{label}.log"
                if log.exists():
                    print("\n".join(log.read_text(errors="replace").splitlines()[-40:]), flush=True)
                raise RuntimeError(f"{label} stopped before writing {path.name}")
        time.sleep(10)


def main() -> None:
    if "OPENAI_BASE_URL" not in os.environ:
        raise RuntimeError("OPENAI_BASE_URL is required for the judge")
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "weights").mkdir(exist_ok=True)
    (RUN / "results").mkdir(exist_ok=True)
    (RUN / "logs").mkdir(exist_ok=True)
    review = Path(os.environ["FALCON_REVIEW"])
    link("sets", review / "sets")
    link("evaldeps", review / "evaldeps")
    setup_queue()
    engine = [PY, "-u", str(HERE / "engine.py")]
    bench = [PY, "-u"]
    if not alive(RUN / "logs" / "controller.pid"):
        spawn("controller", bench + [str(BENCH / "controller.py")], None, BENCH)
    if not alive(RUN / "logs" / "rate-judge.pid"):
        spawn("rate-judge", bench + [str(BENCH / "rate.py"), "judge"], None, BENCH)
    if not alive(RUN / "logs" / "rate-cap.pid"):
        spawn("rate-cap", bench + [str(BENCH / "rate.py"), "cap"], None, BENCH)

    ar = RUN / "weights" / "ar.pt"
    shards = len(GPUS)
    os.environ["FALCON_SHARDS"] = str(shards)
    if not ar.exists():
        if shards == 1:
            if not alive(RUN / "logs" / "extract-ar-0.pid"):
                spawn("extract-ar-0", engine + ["extract-ar", "0", "1"], GPUS[0], HERE)
            wait_outputs(["extract-ar-0"], [ar])
        else:
            ar_parts = [RUN / "weights" / f"ar.{shard}.pt" for shard in range(shards)]
            labels = [f"extract-ar-{shard}" for shard in range(shards)]
            for shard, gpu in enumerate(GPUS):
                if ar_parts[shard].exists() or alive(RUN / "logs" / f"{labels[shard]}.pid"):
                    continue
                spawn(labels[shard], engine + ["extract-ar", str(shard), str(shards)], gpu, HERE)
            wait_outputs(labels, ar_parts)
            subprocess.check_call(engine + ["merge-ar"], cwd=HERE, env=os.environ.copy())
    technical = RUN / "weights" / "technical.pt"
    reference = RUN / "weights" / "reference.json"
    if not technical.exists():
        if not alive(RUN / "logs" / "extract-technical.pid"):
            spawn("extract-technical", engine + ["extract-technical"], GPUS[0], HERE)
        wait_outputs(["extract-technical"], [technical])
    if not reference.exists():
        if not alive(RUN / "logs" / "norms.pid"):
            spawn("norms", engine + ["norms"], GPUS[0], HERE)
        wait_outputs(["norms"], [reference])
    for slot, gpu in enumerate(GPUS[:2]):
        pid = RUN / "logs" / f"work-{slot}.pid"
        if not alive(pid):
            spawn("work-" + str(slot), engine + ["work", str(slot)], gpu, HERE)
    print("FALCON RUNNING", RUN, flush=True)


if __name__ == "__main__":
    main()
