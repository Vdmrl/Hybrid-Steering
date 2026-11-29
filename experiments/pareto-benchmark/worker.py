import json
import sys
import time
import traceback
from statistics import mean

import torch
from engine import Engine, literal_chunk, pref
from queue_db import CONCEPTS, PRIORITY, ROOT, atomic, connection, filename, load, tx


def check_clamp(e):
    mod = sys.modules[e.blocks[e.layers[0]].linear_attn.__class__.__module__]
    gen = torch.Generator(device="cuda").manual_seed(406)

    def random(*shape):
        return torch.randn(shape, device="cuda", generator=gen)

    q, k, v = [random(1, 11, 2, 8) for _ in range(3)]
    g = -random(1, 11, 2).abs()
    beta = random(1, 11, 2).sigmoid()
    u = torch.nn.functional.normalize(random(2, 8), dim=-1)
    target = random(1, 2, 8)
    st = random(1, 2, 8, 8)
    out, actual = literal_chunk(mod, q, k, v, g, beta, u, target, st, True)
    ref = []
    for j in range(11):
        o, st = mod.torch_recurrent_gated_delta_rule(
            q[:, j : j + 1],
            k[:, j : j + 1],
            v[:, j : j + 1],
            g=g[:, j : j + 1],
            beta=beta[:, j : j + 1],
            initial_state=st,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        ref.append(o)
        st = (
            st
            + 0.25
            * u[None, :, :, None]
            * (target - torch.einsum("hk,bhkv->bhv", u, st))[:, :, None, :]
        )
    torch.testing.assert_close(actual, st, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(out, torch.cat(ref, 1), atol=3e-5, rtol=3e-5)


@torch.inference_mode()
def main(slot):
    while not all((ROOT / "weights" / f"norm_{k}.json").exists() for k in CONCEPTS):
        time.sleep(2)
    db = connection()
    with tx(db):
        if not (ROOT / "weights/reference.json").exists():
            norms = [x for k in CONCEPTS for x in load(ROOT / "weights" / f"norm_{k}.json")]
            atomic(
                ROOT / "weights/reference.json",
                dict(
                    residual=mean(x[0] for x in norms), gdn=mean(x[1] for x in norms), n=len(norms)
                ),
            )
        db.execute("update jobs set status='pending' where slot=? and status='running'", (slot,))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    engine = Engine()
    engine.use("numbered")
    check_clamp(engine)
    data = {
        p.stem: load(p)
        for p in (ROOT / "sets").glob("*.json")
        if p.stem
        in ("validation", "alpacaeval", "wildchat", "ifeval", "mmlu", "humaneval", "gsm8k")
    }
    q = data["validation"][0]["prompt"]
    ids = engine.t.encode(pref(engine.t, q), add_special_tokens=False)
    raw = (
        engine.m(input_ids=torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1)
        .logits[0, -1]
        .float()
    )
    ref = engine.prefill(ids, ["gen", "base", None, 0])[1][0]
    common = raw.topk(5).indices
    print(
        "BASE CHECK",
        int(ref.argmax()),
        int(raw.argmax()),
        float((raw[common] - ref[common]).abs().max()),
        flush=True,
    )
    assert torch.isfinite(ref).all() and torch.isfinite(raw).all()
    # Chunk and recurrent BF16 kernels can exchange tokens separated by a fraction of a logit.
    assert raw.max() - raw[ref.argmax()] <= 0.5 and ref.max() - ref[raw.argmax()] <= 0.5
    for meth in ["caa", "rank1", "full", "clamp"]:
        z = engine.prefill(ids, ["prompt", meth, 8 if meth == "caa" else None, 0])[1][0]
        torch.testing.assert_close(z, ref, rtol=0, atol=0)
    print("SMOKE OK", slot, engine.norm, flush=True)
    while not (ROOT / "COMPLETE").exists():
        with tx(db):
            j = db.execute(
                f"select * from jobs where status='pending' order by {PRIORITY}, stage desc,ord limit 1"
            ).fetchone()
            if j:
                db.execute("update jobs set status='running',slot=? where id=?", (slot, j["id"]))
        if not j:
            time.sleep(4)
            continue
        p = filename(j)
        try:
            if not p.exists():
                engine.use(j["k"])
                cfg = json.loads(j["cfg"])
                rs = data[j["suite"]][j["lo"] : j["hi"]]
                answers = []
                tic = time.monotonic()
                batch = 32 if j["suite"] not in ("gsm8k", "mmlu") else 16
                index = 0
                while index < len(rs):
                    try:
                        part = engine.batch_full(
                            rs[index : index + batch], cfg, j["cap"], j["suite"]
                        )
                        answers += part
                        index += len(part)
                    except torch.OutOfMemoryError:
                        if batch <= 1:
                            raise
                        batch = max(1, batch // 2)
                    torch.cuda.empty_cache() if batch == 1 else None
                elapsed = time.monotonic() - tic
                atomic(p, dict(cfg=cfg, k=j["k"], suite=j["suite"], rows=answers, seconds=elapsed))
            else:
                elapsed = load(p)["seconds"]
            with tx(db):
                db.execute(
                    "update jobs set status='generated',secs=? where id=?", (elapsed, j["id"])
                )
            print("DONE", j["id"], j["k"], j["stage"], j["cfg"], round(elapsed, 2), flush=True)
        except Exception:
            with tx(db):
                db.execute("update jobs set status='failed' where id=?", (j["id"],))
            traceback.print_exc()
            raise


if __name__ == "__main__":
    main(int(sys.argv[1]))
