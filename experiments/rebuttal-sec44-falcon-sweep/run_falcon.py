"""Stable task IDs, per-GPU subprocess shards and a shared blind export."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

from preflight_falcon import atomic, sha

HERE = Path(__file__).resolve().parent
TAGS = "NFTRP"
ROUTES = {
    name: list(range(start, start + n))
    for name, start, n in (
        ("all44", 0, 44),
        ("mid22", 11, 22),
        ("early_mid22", 5, 22),
        ("late_mid22", 17, 22),
    )
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def line(row):
    return json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n"


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for row in rows:
            f.write(line(row).encode("ascii"))
    tmp.replace(path)


def stable(*content):
    return hashlib.sha256(
        json.dumps(content, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    ).hexdigest()


def geometric(bounds, n):
    lo, hi = bounds
    values = [float(f"{lo * (hi / lo) ** (i / (n - 1)):.8g}") for i in range(n)]
    assert len(set(values)) == n
    return values


def singleton(method, route, tag, mode, value, window=None, beta=0, variant="rss"):
    return {
        "id": f"{tag}-{route}-{mode}-{value:g}-{variant}-b{beta:g}-w{window}",
        "method": method,
        "lambda": 1.0,
        "variant": variant,
        "concepts": {
            tag: {
                "layers": ROUTES[route],
                "norm_mode": mode,
                "value": value,
                "window": window,
                "beta": beta,
            }
        },
    }


def conditions(job):
    method = job["runner"]
    baseline = {
        "id": "baseline",
        "method": method,
        "lambda": 1.0,
        "variant": "none",
        "concepts": {},
    }
    if "conditions" in job:
        if "frozen_configs" not in job:
            return job["conditions"]
        frozen = read(HERE / job["frozen_configs"])["concepts"]
        expanded = []
        for row in job["conditions"]:
            active = row["active"]
            assert active and len(set(active)) == len(active)
            bank = frozen[row["method"]]
            specs = {tag: dict(bank[tag]) for tag in active}
            for tag, spec in specs.items():
                if "beta_override" in row:
                    assert row["method"] == "falcon_hys"
                    spec["beta"] = row["beta_override"]
                if "values" in row:
                    spec["value"] = row["values"][tag]
            condition = {
                k: v for k, v in row.items() if k not in {"active", "beta_override", "values"}
            }
            expanded.append({**condition, "concepts": specs})
        return expanded
    if "sweep_points" in job:
        return ([{**baseline, "method": "falcon_hys"}] if job["baseline"] else []) + [
            singleton(
                point["method"],
                point["route"],
                point["tag"],
                point["norm_mode"],
                value,
                point.get("window"),
                beta,
                point.get("variant", "rss"),
            )
            for point in job["sweep_points"]
            for value in point["values"]
            for beta in point.get("betas", [0])
        ]
    out = [baseline] if job["baseline"] else []
    if method == "falcon_hys":
        for grid in job["grids"]:
            for tag in grid.get("tags", TAGS):
                for v in geometric(job["alpha_bounds"][tag], grid["points"]):
                    for beta in grid["betas"]:
                        out.append(
                            singleton(
                                method,
                                grid["route"],
                                tag,
                                "natural",
                                v,
                                grid.get("window"),
                                beta,
                                grid["variant"],
                            )
                        )
    else:
        for route in job["routes"]:
            for mode in ("natural", "unit"):
                for tag in TAGS:
                    for v in geometric(job[mode][tag], job["points"]):
                        out.append(singleton(method, route, tag, mode, v))
        for spec in job["windows"]:
            tag, mode = spec["tag"], spec["norm_mode"]
            for v in geometric(job[mode][tag], spec["points"]):
                out.append(singleton(method, spec["route"], tag, mode, v, spec["window"]))
    return out


def tasks(job, bank):
    methods = ("falcon_hys", "falcon_caa")
    assert job["runner"] in (*methods, "mixed")
    assert job["runner"] != "mixed" or "conditions" in job or "sweep_points" in job
    assert type(job["max_new_tokens"]) is int and job["max_new_tokens"] > 0
    assert len({p["id"] for p in bank}) == len(bank) > 0
    cs = conditions(job)
    assert len(cs) == len({c["id"] for c in cs})
    out = {}
    for c in cs:
        assert c["method"] in methods and job["runner"] in ("mixed", c["method"])
        assert math.isfinite(c["lambda"]) and c["lambda"] > 0
        assert set(c["concepts"]) <= set(TAGS)
        assert c["variant"] in (
            {"rss", "none"}
            if c["method"] == "falcon_caa"
            else {"clamp", "no_clamp", "no_rss", "no_gram", "none"}
        )
        assert bool(c["concepts"]) == (c["variant"] != "none")
        for s in c["concepts"].values():
            assert isinstance(s["layers"], list) and len(s["layers"]) == len(set(s["layers"])) > 0
            assert all(type(i) is int and i in range(44) for i in s["layers"])
            assert (
                s["norm_mode"] in ("natural", "unit")
                and math.isfinite(s["value"])
                and s["value"] > 0
            )
            assert s["window"] is None or (type(s["window"]) is int and s["window"] > 0)
            if c["method"] == "falcon_hys":
                assert s["norm_mode"] == "natural"
                assert 0 <= s["beta"] <= 1
        splits = c.get("prompt_splits", job.get("prompt_splits"))
        if splits is not None:
            assert splits and set(splits) <= {p.get("split") for p in bank}
        for p in bank:
            if splits is not None and p.get("split") not in splits:
                continue
            task_id = stable(job["id"], job["max_new_tokens"], c, p)
            out[task_id] = {
                "task_id": task_id,
                "answer_id": f"answer-{stable(task_id, 'blind')[:24]}",
                "prompt_id": p["id"],
                "prompt": p["text"],
                "condition": c,
            }
    assert len(out) == job["expected"] == len({r["answer_id"] for r in out.values()})
    return out


def prior(path, planned):
    rows = {}
    for f in sorted((path / "workers").glob("*/rows.jsonl")):
        payload = f.read_bytes()
        for b in payload.split(b"\n")[:-1]:  # only the last unterminated append may be torn
            row = json.loads(b)
            t = row["task_id"]
            if t not in planned or t in rows or any(row[k] != v for k, v in planned[t].items()):
                raise ValueError(f"Invalid or duplicate task_id: {t} in {f}")
            rows[t] = row
    return rows


def blind(rows):
    ordered = sorted(rows, key=lambda r: r["answer_id"])
    random.Random(20261009).shuffle(ordered)
    groups = {}
    for row in ordered:
        id = row["prompt_id"]
        group = groups.setdefault(id, {"prompt_id": id, "scenario": row["prompt"], "answers": []})
        assert group["scenario"] == row["prompt"]
        group["answers"].append({"answer_id": row["answer_id"], "text": row["response"]})
    return list(groups.values())


def direction_keys(tasks):
    return sorted(
        {(r["condition"]["method"], tag) for r in tasks for tag in r["condition"]["concepts"]}
    )


def worker(path):
    import torch
    from extract_falcon_vectors import direction
    from falcon_runtime import generate, load_runtime

    chunk = read(path)
    torch.set_num_threads(4)
    # Linux workers share a model-load lock to avoid simultaneous BF16 host allocations.
    from fcntl import LOCK_EX, flock

    with Path(chunk["load_lock"]).open("a+b") as lock:
        flock(lock, LOCK_EX)
        model, tok = load_runtime(chunk["model"])
        banks = {"falcon_hys": {}, "falcon_caa": {}}
        for method, tag in direction_keys(chunk["tasks"]):
            banks[method][tag] = direction(
                Path(chunk["vectors"]), chunk["model"], method, tag, "cuda:0"
            )
    with path.with_name("rows.jsonl").open("xb") as f:
        for r in chunk["tasks"]:
            c = r["condition"]
            result = generate(model, tok, r["prompt"], chunk["cap"], banks[c["method"]], c)
            f.write(line({**r, **result}).encode("ascii"))
            f.flush()


@contextmanager
def exclusive(path):
    lock = path / ".running"
    lock.mkdir()
    try:
        yield
    finally:
        lock.rmdir()


def dispatch(a, job, pending, meta):
    attempt = uuid.uuid4().hex[:12]
    slots = [gpu for gpu in a.gpus.split(",") for _ in range(a.workers_per_gpu)]
    processes = []
    try:
        for idx, gpu in enumerate(slots):
            shard = pending[idx :: len(slots)]
            if not shard:
                continue
            work = a.output / "workers" / f"{attempt}-{idx:02d}"
            chunk = work / "shard.json"
            atomic(
                chunk,
                {
                    "model": meta,
                    "cap": job["max_new_tokens"],
                    "runner": job["runner"],
                    "tasks": shard,
                    "vectors": str(a.vectors.resolve()),
                    "load_lock": str((a.output.parent / ".falcon-load.lock").resolve()),
                },
            )
            with (work / "worker.log").open("wb") as log:
                p = subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(chunk.resolve()),
                    ],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            processes.append((p, work))
        failed = [str(work / "worker.log") for p, work in processes if p.wait() != 0]
        if failed:
            raise RuntimeError(
                "Falcon worker(s) failed; resume after reading logs: " + ", ".join(failed)
            )
    finally:
        for p, _ in processes:
            if p.poll() is None:
                p.terminate()
        for p, _ in processes:
            if p.poll() is None:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def run(a):
    job = read(a.job)
    if a.runner != job["runner"]:
        raise ValueError("Runner and job disagree")
    if (
        not re.fullmatch(r"\d+(,\d+)*", a.gpus)
        or len(set(a.gpus.split(","))) != len(a.gpus.split(","))
        or a.workers_per_gpu < 1
    ):
        raise ValueError("Provide unique GPU indices and positive worker count")
    planned = tasks(job, read(HERE / job["prompt_bank"]))
    n = len(a.gpus.split(",")) * a.workers_per_gpu
    if a.dry_run:
        print(
            json.dumps(
                {
                    "job": job["id"],
                    "runner": a.runner,
                    "answers": len(planned),
                    "max_new_tokens": job["max_new_tokens"],
                    "plan": [
                        [g, len(list(planned)[i::n])]
                        for i, g in enumerate(
                            g for g in a.gpus.split(",") for _ in range(a.workers_per_gpu)
                        )
                    ],
                }
            )
        )
        return
    if not a.preflight or not a.vectors or not a.output:
        raise ValueError("Real run requires --preflight, --vectors and --output")
    from extract_falcon_vectors import direction, meta_identity
    from falcon_runtime import SYSTEM

    meta = read(a.preflight)
    a.output.mkdir(parents=True, exist_ok=True)
    with exclusive(a.output):
        keys = direction_keys(planned.values())
        for method, tag in keys:
            direction(a.vectors, meta, method, tag)
        files = {p.name: sha(p) for p in HERE.glob("*.py")}
        fp = stable(
            meta_identity(meta),
            list(planned),
            files,
            SYSTEM,
            {f"{method}/{tag}": sha(a.vectors / method / f"{tag}.json") for method, tag in keys},
        )
        manifest = a.output / "manifest.json"
        if manifest.exists() and (not a.resume or read(manifest)["fingerprint"] != fp):
            raise ValueError("Existing output requires --resume and identical job/model/directions")
        status = {
            "fingerprint": fp,
            "job": job["id"],
            "model": meta_identity(meta),
            "system_prompt": SYSTEM,
            "expected_answers": len(planned),
            "status": "running",
            "code_sha256": files,
        }
        atomic(manifest, status)
        done = prior(a.output, planned)
        dispatch(a, job, [r for t, r in planned.items() if t not in done], meta)
        done = prior(a.output, planned)
        if done.keys() != planned.keys():
            raise ValueError("Incomplete Falcon job; resume required")
        rows = [done[t] for t in planned]
        write_rows(a.output / "generations.jsonl", rows)
        packed = blind(rows)
        write_rows(a.output / "blind.jsonl", packed)
        write_rows(a.output / "judge_input.jsonl", packed)
        atomic(
            manifest,
            {
                **status,
                "status": "complete",
                "completed": len(rows),
                "blind_sha256": sha(a.output / "blind.jsonl"),
            },
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runner", nargs="?", choices=["falcon_hys", "falcon_caa", "mixed"])
    p.add_argument("--worker", type=Path)
    p.add_argument("--job", type=Path)
    p.add_argument("--preflight", type=Path)
    p.add_argument("--vectors", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--workers-per-gpu", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.worker:
        worker(a.worker)
    else:
        if not a.runner or not a.job:
            p.error("runner and --job required")
        import signal

        def terminate(_sig, _frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, terminate)
        run(a)


if __name__ == "__main__":
    main()
