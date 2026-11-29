"""Prepare inputs, check the frozen validation plan, or run/resume the benchmark."""

import argparse
import contextlib
import fcntl
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from paths import HERE, LANGUAGES, ROOT, STYLES
from prepare import prepare
from queue_db import setup


@contextlib.contextmanager
def lock_run():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "run.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another launcher owns {ROOT}") from exc
        yield


def supervise(tasks):
    children = []
    try:
        for label, script, args, extra in tasks:
            env = os.environ | extra
            log = ROOT / "logs" / (label + ".log")
            with log.open("ab") as output:
                children.append(
                    (
                        label,
                        log,
                        subprocess.Popen(
                            [sys.executable, "-u", str(HERE / script), *args],
                            env=env,
                            stdout=output,
                            stderr=subprocess.STDOUT,
                        ),
                    )
                )
        while children:
            for child in list(children):
                label, log, proc = child
                status = proc.poll()
                if status is None:
                    continue
                if status:
                    raise RuntimeError(f"{label} exited {status}. See {log}")
                children.remove(child)
            if children:
                time.sleep(1)
    finally:
        for _, _, proc in children:
            if proc.poll() is None:
                proc.terminate()
        for _, _, proc in children:
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "plan", "check", "run", "status"])
    parser.add_argument(
        "--frozen-dir", type=Path, help="Existing sets/ and input/; optional evaldeps/"
    )
    parser.add_argument("--raw-dir", type=Path, help="Upstream dataset download cache")
    parser.add_argument(
        "--gpus",
        default=os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"),
        help="Comma-separated visible GPU identifiers",
    )
    args = parser.parse_args()
    if args.command == "plan":
        print(
            "8 concepts × 126 coarse configurations; 8 → 32 → 100 validation questions; optional α/3 rescue on 100. For each of 10 families, freeze a validation anchor and evaluate α × [0.25,0.5,1,1.5,2] on 964 test tasks; one shared baseline."
        )
        return
    if args.command == "status":
        with sqlite3.connect((ROOT / "queue.sqlite").as_uri() + "?mode=ro", uri=True) as db:
            print("concept stage suite planned generated rated")
            for row in db.execute(
                "select k,stage,suite,sum(hi-lo),sum((status='generated')*(hi-lo)),sum((score='done')*(hi-lo)) from jobs group by k,stage,suite order by stage,k,suite"
            ):
                print(*row)
        return
    with lock_run():
        prepare(args.frozen_dir, args.raw_dir)
        if args.command == "prepare":
            return
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT / "evaldeps"), str(HERE), os.environ.get("PYTHONPATH", "")]
        )
        os.environ["NLTK_DATA"] = str(ROOT / "evaldeps/nltk_data")
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        supervise([("check", "check.py", [], {})])
        if args.command == "check":
            return
        setup()
        if (ROOT / "COMPLETE").exists():
            supervise([("report", "report.py", [], {})])
            return
        if not os.environ.get("OPENAI_BASE_URL"):
            parser.error("Set OPENAI_BASE_URL to the DeepSeek vLLM API before generation.")
        gpus = [v.strip() for v in args.gpus.split(",") if v.strip()]
        if not gpus or len(gpus) != len(set(gpus)):
            parser.error("Specify distinct GPU identifiers")
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        for start in range(0, len(LANGUAGES), len(gpus)):
            tasks = []
            for n, gpu in enumerate(gpus[: len(LANGUAGES) - start]):
                lang, style = LANGUAGES[start + n], STYLES[start + n]
                if all(
                    (ROOT / "weights" / name).exists()
                    for k in (lang, style)
                    for name in (f"{k}.pt", f"norm_{k}.json")
                ):
                    continue
                tasks.append(
                    ("extract-" + lang, "extract.py", [lang, style], {"CUDA_VISIBLE_DEVICES": gpu})
                )
            supervise(tasks)
        # This launcher owns every worker. Also reclaim slots omitted after a resize.
        with sqlite3.connect(ROOT / "queue.sqlite") as db:
            db.execute(
                "update jobs set status='pending',slot=NULL where status in ('running','failed')"
            )
        tasks = [
            ("gpu" + str(i), "worker.py", [str(i)], {"CUDA_VISIBLE_DEVICES": gpu})
            for i, gpu in enumerate(gpus)
        ]
        tasks += [
            ("controller", "controller.py", [], {}),
            ("judge", "rate.py", ["judge"], {}),
            ("capabilities", "rate.py", ["cap"], {}),
            ("report", "report.py", [], {}),
        ]
        for phase in ("styles", "languages"):
            if not (ROOT / f"calibration_{phase}.json").exists():
                tasks.append(("calibrate-" + phase, "calibration.py", [phase], {}))
        supervise(tasks)


if __name__ == "__main__":
    main()
