import json
import os
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import falcon_runtime
import pytest
import run_falcon
import torch
from cache import recurrent_tensor
from falcon_runtime import forward, generate, phases
from preflight_falcon import attach
from run_falcon import HERE, blind, conditions, line, prior, read, tasks, write_rows


@pytest.mark.parametrize(("name", "expected"), [("1_falcon_hys", 1768), ("2_falcon_caa", 2048)])
def test_grid(name, expected):
    job = read(HERE / f"jobs/job{name}_sweep.json")
    bank = read(HERE / job["prompt_bank"])
    assert len(bank) == 8
    cs = conditions(job)
    assert all(len(c["concepts"]) <= 1 for c in cs)
    assert len(tasks(job, bank)) == expected
    assert sum(not c["concepts"] for c in cs) == (name.startswith("1"))


def test_stage1b_grids():
    external = read(HERE / "falcon_external98.json")
    prose = read(HERE / "falcon_dev8_prose.json")
    old = read(HERE / "falcon_dev8.json")
    assert Counter(p["split"] for p in external) == {
        "simple50": 50,
        "heldout32": 32,
        "independent16": 16,
    }
    assert len({p["text"].casefold().strip() for p in external + prose + old}) == 114
    expected = {
        "baselines": 98,
        "numbered_and_leak": 232,
        "probabilistic_refine": 176,
        "theistic_refine": 144,
    }
    ids = set()
    for name, count in expected.items():
        job = read(HERE / f"jobs/job1b_falcon_{name}.json")
        planned = tasks(job, read(HERE / job["prompt_bank"]))
        assert len(planned) == count and ids.isdisjoint(planned)
        assert job["max_new_tokens"] == 1024
        ids.update(planned)
        if name == "numbered_and_leak":
            assert Counter((c["method"], "".join(c["concepts"])) for c in conditions(job)) == {
                ("falcon_hys", ""): 1,
                ("falcon_hys", "N"): 11,
                ("falcon_caa", "N"): 11,
                ("falcon_hys", "P"): 3,
                ("falcon_caa", "P"): 3,
            }
    assert len(ids) == 650


def test_stage2_grid():
    bank = read(HERE / "falcon_external98.json")
    expected = {
        "indep16_and_beta_k1": (512, 1024),
        "headtohead": (720, 2048),
        "ablations_k5": (492, 2048),
        "heldout32_hys_lattice": (928, 2048),
        "heldout32_caa_lattice": (928, 2048),
    }
    ids, answer_ids, cells = set(), set(), set()
    plans = {}
    bank_split = {p["id"]: p["split"] for p in bank}
    for name, (n, cap) in expected.items():
        job = read(HERE / f"jobs/job2_falcon_{name}.json")
        assert job["max_new_tokens"] == cap
        rows = plans[name] = list(tasks(job, bank).values())
        assert len(rows) == n
        for r in rows:
            assert r["task_id"] not in ids and r["answer_id"] not in answer_ids
            ids.add(r["task_id"])
            answer_ids.add(r["answer_id"])
            # IDs alone could hide duplicated intervention settings in different jobs.
            c = {k: v for k, v in r["condition"].items() if k not in {"id", "prompt_splits"}}
            cell = run_falcon.stable(r["prompt_id"], c, cap)
            assert cell not in cells
            cells.add(cell)
    assert len(ids) == len(answer_ids) == len(cells) == 3580
    h2h = plans["headtohead"]
    assert Counter(bank_split[r["prompt_id"]] for r in h2h) == {"heldout32": 320, "simple50": 400}
    for method in ("hys", "caa"):
        compared = h2h + plans[f"heldout32_{method}_lattice"]
        lattice = Counter(
            (r["prompt_id"], "".join(r["condition"]["concepts"]))
            for r in compared
            if r["condition"]["method"] == f"falcon_{method}"
            and r["condition"]["lambda"] == 1
            and bank_split[r["prompt_id"]] == "heldout32"
        )
        assert len(lattice) == 31 * 32 and set(lattice.values()) == {1}

    k1 = {r["condition"]["id"]: r["condition"] for r in plans["indep16_and_beta_k1"]}
    assert len(k1) == 32
    for tag in "NFTRP":
        main = k1[f"hys_{tag}_l1"]["concepts"][tag]
        hard = k1[f"beta_hard_100_matched_{tag}"]["concepts"][tag]
        assert hard == {**main, "beta": 1}
    french = k1["hys_F_l1"]["concepts"]["F"]
    assert french["beta"] == 0
    assert k1["beta_unified_008_F"]["concepts"]["F"] == {**french, "beta": 0.08}
    assert k1["beta_hard_100_cons_F"]["concepts"]["F"] == {**french, "beta": 1, "value": 0.170}
    assert k1["beta_hard_100_mid_F"]["concepts"]["F"] == {**french, "beta": 1, "value": 0.5311}
    ab = {r["condition"]["id"]: r["condition"] for r in plans["ablations_k5"]}
    assert all(s["beta"] == 0.08 for s in ab["beta_unified_008"]["concepts"].values())
    for arm, strength in (("matched", 0.75), ("scaled", 0.25)):
        hard = ab[f"beta_hard_100_{arm}"]
        assert hard["lambda"] == strength and all(s["beta"] == 1 for s in hard["concepts"].values())


def test_dynamic_rss():
    bank = {
        "N": {0: torch.tensor([2.0, 0]), 1: torch.tensor([2.0, 0])},
        "P": {1: torch.tensor([1.0, 0]), 2: torch.tensor([0.0, 1])},
    }
    spec = {
        "N": {"layers": [0, 1], "norm_mode": "natural", "value": 0.5, "window": 28},
        "P": {"layers": [1, 2], "norm_mode": "unit", "value": 2**0.5, "window": 32},
    }
    out = phases(bank, spec, 1, "falcon_caa")
    torch.testing.assert_close(out[0][1], torch.tensor([2**0.5, 0]))
    torch.testing.assert_close(out[0][0], torch.tensor([1.0, 0]))
    torch.testing.assert_close(out[0][2], torch.tensor([0.0, 1]))
    assert set(out[28]) == {1, 2}
    torch.testing.assert_close(out[28][1], torch.tensor([1.0, 0]))
    assert out[32] == {}
    combo = {
        "id": "combo",
        "method": "falcon_caa",
        "lambda": 0.75,
        "variant": "rss",
        "concepts": spec,
    }
    assert (
        len(
            tasks(
                {
                    "id": "fixture",
                    "runner": "falcon_caa",
                    "expected": 1,
                    "max_new_tokens": 8,
                    "conditions": [combo],
                },
                [{"id": "q", "text": "question"}],
            )
        )
        == 1
    )


def test_resume_and_ascii(tmp_path):
    planned = {
        "t": {"task_id": "t", "answer_id": "answer-id", "prompt_id": "q", "prompt": "question"}
    }
    row = {**planned["t"], "response": "café\x85hello\u2028world"}
    shard = tmp_path / "workers" / "worker-01"
    shard.mkdir(parents=True)
    (shard / "rows.jsonl").write_bytes(line(row).encode("ascii") + b'{"torn"')
    assert prior(tmp_path, planned) == {"t": row}
    write_rows(tmp_path / "blind.jsonl", blind([row]))
    raw = (tmp_path / "blind.jsonl").read_bytes()
    assert len(raw.decode("ascii").splitlines()) == 1 and b"\\u0085" in raw
    assert json.loads(raw)["answers"][0] == {"answer_id": "answer-id", "text": row["response"]}
    other = tmp_path / "workers" / "worker-02"
    other.mkdir()
    write_rows(other / "rows.jsonl", [row])
    with pytest.raises(ValueError, match="duplicate task_id"):
        prior(tmp_path, planned)


def test_frozen_parsers(tmp_path):
    paths = [os.getenv(k) for k in ("FALCON_TRAIT_JUDGE_PATH", "FALCON_QUALITY_JUDGE_PATH")]
    if not all(paths):
        pytest.skip("Set paths to the two original offline judge snapshots")
    path = tmp_path / "blind.jsonl"
    write_rows(
        path,
        blind(
            [
                {
                    "prompt_id": "q",
                    "answer_id": "opaque-id",
                    "prompt": "question",
                    "response": "café\x85answer",
                }
            ]
        ),
    )
    commands = [
        r"from ready_judge.core import input_rows; import sys; r=input_rows(sys.argv[1]); assert r[0]['text']=='caf\u00e9\x85answer'",
        r"from hybrid_judge.runner import read_jsonl,trait_tasks; from pathlib import Path; import sys; [(p,a)]=list(trait_tasks(read_jsonl(Path(sys.argv[1])))); assert a.text=='caf\u00e9\x85answer'",
    ]
    for root, src in zip(paths, commands, strict=True):
        subprocess.run(
            [sys.executable, "-B", "-c", src, str(path)],
            check=True,
            env={**os.environ, "PYTHONPATH": root},
        )


def test_real_pinned_falcon_cpu(monkeypatch):
    from transformers import FalconH1Config, FalconH1ForCausalLM

    torch.set_num_threads(1)
    cfg = FalconH1Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        mamba_d_ssm=16,
        mamba_d_head=8,
        mamba_n_heads=2,
        mamba_d_state=4,
        mamba_d_conv=3,
        mamba_chunk_size=4,
        mamba_rms_norm=True,
        pad_token_id=0,
        eos_token_id=31,
    )
    model = FalconH1ForCausalLM(cfg).to(torch.bfloat16).eval()
    meta = attach(model, n=2)
    assert meta["original_formula_sha256"].startswith("36f2451")
    with torch.inference_mode():
        state = recurrent_tensor(forward(model, [1, 2, 3]).past_key_values, 0)
    assert state.shape == (1, 2, 8, 4)
    monkeypatch.setattr(falcon_runtime, "prefix", lambda *_: [1, 2, 3])
    tok = SimpleNamespace(
        encode=lambda *_, **_kw: [4],
        decode=lambda ids, **_: " ".join(map(str, ids)),
        eos_token_id=31,
    )
    cases = [
        ("falcon_hys", "none", {}, {}),
        (
            "falcon_hys",
            "clamp",
            {"N": {0: torch.ones_like(state)}},
            {"N": {"layers": [0], "norm_mode": "natural", "value": 0.1, "window": 1, "beta": 0.1}},
        ),
        (
            "falcon_hys",
            "no_clamp",
            {"N": {0: torch.ones_like(state)}},
            {"N": {"layers": [0], "norm_mode": "natural", "value": 0.1, "window": None, "beta": 0}},
        ),
        (
            "falcon_caa",
            "rss",
            {"N": {0: torch.ones(16)}},
            {"N": {"layers": [0], "norm_mode": "unit", "value": 0.5, "window": 1}},
        ),
    ]
    for method, variant, bank, spec in cases:
        row = generate(
            model,
            tok,
            "q",
            3,
            bank,
            {"method": method, "variant": variant, "concepts": spec, "lambda": 1},
        )
        assert 0 <= len(row["token_ids"]) <= 3 and row["finish_reason"] in ("eos", "length")

    # Model really runs the BF16 Mamba path. Trace the live cache edits:
    # F is single-write, N expires at t=2; only R then remains.
    spec = {
        "F": {"layers": [0, 1], "norm_mode": "natural", "value": 0.1, "window": None, "beta": 0},
        "R": {"layers": [1], "norm_mode": "natural", "value": 0.2, "window": None, "beta": 0.2},
        "N": {"layers": [0, 1], "norm_mode": "natural", "value": 0.1, "window": 2, "beta": 0.1},
    }
    v = torch.ones_like(state, dtype=torch.float32)
    w = v.clone()
    w[..., 0] += 1
    u = v.clone()
    u[..., 1] -= 0.5
    bank = {"F": {0: v, 1: v}, "R": {1: w}, "N": {0: u, 1: u}}
    model.generation_config.eos_token_id = None
    tok.eos_token_id = None
    clamp = falcon_runtime.clamp
    traces = {}
    for variant in ("clamp", "no_rss", "no_gram", "no_clamp"):
        trace = traces[variant] = []

        def observe(block, cache, specs, t, trace=trace):
            clamp(block, cache, specs, t)
            trace.append(
                (
                    t,
                    {layer: data[0] for layer, data in block.items()},
                    {layer: recurrent_tensor(cache, layer).clone() for layer in block},
                )
            )

        monkeypatch.setattr(falcon_runtime, "clamp", observe)
        combo = {
            "id": "mixed-stage2",
            "method": "falcon_hys",
            "variant": variant,
            "concepts": spec,
            "lambda": 0.75,
        }
        assert (
            len(
                tasks(
                    {
                        "id": "stage2",
                        "runner": "falcon_hys",
                        "max_new_tokens": 3,
                        "expected": 1,
                        "conditions": [combo],
                    },
                    [{"id": "q", "text": "question"}],
                )
            )
            == 1
        )
        assert len(generate(model, tok, "q", 3, bank, combo)["token_ids"]) == 3
        assert trace[0][1] == {0: ["F", "N"], 1: ["F", "R", "N"]}
        if variant == "no_clamp":
            assert len(trace) == 1
        else:
            assert trace[1][1] == {0: ["N"], 1: ["R", "N"]}
            assert trace[2][1] == {1: ["R"]}
    assert not torch.equal(traces["no_rss"][0][2][1], traces["clamp"][0][2][1])
    torch.testing.assert_close(traces["no_gram"][0][2][1], traces["clamp"][0][2][1])
    assert not torch.equal(traces["no_gram"][1][2][1], traces["clamp"][1][2][1])
    torch.testing.assert_close(traces["no_clamp"][0][2][1], traces["clamp"][0][2][1])

    # Take the arm definitions from the real configuration, not a mock beta.
    stage2 = conditions(read(HERE / "jobs/job2_falcon_ablations_k5.json"))
    first_writes = {}
    for condition in stage2:
        if condition["id"] not in (
            "beta_unified_008",
            "beta_hard_100_matched",
            "beta_hard_100_scaled",
        ):
            continue
        tiny = {
            tag: {**spec[tag], "beta": condition["concepts"][tag]["beta"]}
            for tag in ("F", "R", "N")
        }
        seen = []

        def check_projection(block, cache, specs, t, seen=seen, arm=condition["id"]):
            clamp(block, cache, specs, t)
            seen.append((t, block[1][0], specs["F"]["beta"]))
            if t == 0:
                first_writes[arm] = recurrent_tensor(cache, 1).clone()
            if specs["F"]["beta"] == 1:
                for layer, (_, basis, inv, target, _) in block.items():
                    actual = inv @ (basis @ recurrent_tensor(cache, layer).float().flatten())
                    torch.testing.assert_close(actual, target, atol=2e-6, rtol=2e-5)

        monkeypatch.setattr(falcon_runtime, "clamp", check_projection)
        result = generate(model, tok, "q", 3, bank, {**condition, "concepts": tiny})
        assert len(result["token_ids"]) == 3
        beta = condition["concepts"]["F"]["beta"]
        assert seen == [
            (0, ["F", "R", "N"], beta),
            (1, ["F", "R", "N"], beta),
            (2, ["F", "R"], beta),
        ]
    torch.testing.assert_close(
        first_writes["beta_unified_008"], first_writes["beta_hard_100_matched"], atol=0, rtol=0
    )


def test_dispatch_routes_and_keeps_completed_shards(tmp_path, monkeypatch):
    calls = []
    planned = {str(i): {"task_id": str(i)} for i in range(16)}
    args = SimpleNamespace(gpus="0,1", workers_per_gpu=2, output=tmp_path, vectors=tmp_path)
    job = {"runner": "falcon_caa", "max_new_tokens": 8}

    def spawn(argv, *, env, stdout, stderr):
        path = run_falcon.Path(argv[-1])
        chunk = read(path)
        calls.append((env["CUDA_VISIBLE_DEVICES"], [r["task_id"] for r in chunk["tasks"]]))
        failed = len(calls) == 2
        segment = chunk["tasks"][:1] if failed else chunk["tasks"]
        write_rows(path.with_name("rows.jsonl"), segment)
        return SimpleNamespace(wait=lambda: int(failed), poll=lambda: int(failed))

    monkeypatch.setattr(run_falcon.subprocess, "Popen", spawn)
    with pytest.raises(RuntimeError, match="worker"):
        run_falcon.dispatch(args, job, list(planned.values()), {})
    assert [g for g, _ in calls] == ["0", "0", "1", "1"]
    assert [len(ids) for _, ids in calls] == [4] * 4
    assert set(planned) - set(prior(tmp_path, planned)) == {"5", "9", "13"}
    args.workers_per_gpu = 1
    run_falcon.dispatch(args, job, [planned[t] for t in ("5", "9", "13")], {})
    assert prior(tmp_path, planned) == planned
