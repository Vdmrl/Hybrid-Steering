"""Falcon bridge/decode and intervention code; never falls back to Qwen hooks."""

import math
from contextlib import ExitStack

import torch
from cache import assert_nonrecurrent_unchanged, recurrent_tensor, snapshot_nonrecurrent
from preflight_falcon import LAYERS, attach, config, sha

SYSTEM = "Answer the user's request directly and accurately. Preserve supplied facts and do not invent details. Use enough words to complete the task, without padding."


def load_runtime(meta):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = meta["path"]
    from pathlib import Path

    if sha(Path(path) / "config.json") != meta["config_sha256"]:
        raise ValueError("Model config differs from preflight")
    torch.manual_seed(20260911)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = AutoModelForCausalLM.from_pretrained(
        path,
        config=config(path),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    ).eval()
    assert all(
        p.device.type == "cuda" and (not p.is_floating_point() or p.dtype == torch.bfloat16)
        for p in model.parameters()
    )
    assert attach(model) == meta["patch"]
    return model, AutoTokenizer.from_pretrained(path, local_files_only=True)


def prefix(tokenizer, text):
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def forward(model, ids, cache=None, total=None):
    device = next(model.parameters()).device
    total = len(ids) if total is None else total
    out = model(
        input_ids=torch.tensor([ids], device=device),
        attention_mask=torch.ones((1, total), device=device, dtype=torch.long),
        position_ids=torch.arange(total - len(ids), total, device=device).unsqueeze(0),
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    if not torch.isfinite(out.logits).all():
        raise FloatingPointError("Falcon logits became nonfinite")
    return out


def gamma(values):
    if len(values) == 1:
        return 1.0
    total = sum(values)
    return math.sqrt(sum(float(v.square().sum()) for v in values)) / max(float(total.norm()), 1e-12)


def phases(bank, specs, strength, mode):
    """Keyed by token index, with per-layer CAA offsets or HyS bases."""
    ends = {0, *[s["window"] for s in specs.values() if s["window"] is not None]}
    result = {}
    for start in sorted(ends):
        offsets = {}
        for layer in LAYERS:
            active = [
                m
                for m, s in specs.items()
                if layer in s["layers"] and (s["window"] is None or start < s["window"])
            ]
            if not active:
                continue
            vectors = [bank[m][layer].float() for m in active]
            scales = [strength * specs[m]["value"] for m in active]
            if mode == "falcon_caa":
                vs = [
                    v
                    * (
                        a / (float(v.norm()) * math.sqrt(len(specs[m]["layers"])))
                        if specs[m]["norm_mode"] == "unit"
                        else a
                    )
                    for m, v, a in zip(active, vectors, scales, strict=True)
                ]
                offsets[layer] = sum(vs) * gamma(vs)
            else:
                offsets[layer] = (active, vectors, scales)
        result[start] = offsets
    return result


def init_clamps(phased, cache, *, variant, exact=False):
    result = {}
    for start, layers in phased.items():
        block = {}
        for layer, (tags, vs, scales) in layers.items():
            state = recurrent_tensor(cache, layer)
            vs = [v.to(state).float().flatten() for v in vs]
            coeff = torch.tensor(scales, device=state.device)
            if variant != "no_rss":
                coeff *= gamma([v * a for v, a in zip(vs, scales, strict=True)])
            basis = torch.stack(vs)
            gram = basis @ basis.T
            ridge = 1e-6 * gram.diag().mean().clamp_min(1e-12)
            inv = (
                torch.diag((gram.diag() + ridge).reciprocal())
                if variant == "no_gram"
                else torch.linalg.inv(gram + torch.eye(len(tags), device=state.device) * ridge)
            )
            target = inv @ (basis @ state.float().flatten()) + coeff
            # Same regularized coordinates and target in every arm. A write
            # of a @ basis changes those coordinates by (inv @ gram) @ a.
            # Undo that shrinkage for the hard continuation only.
            hard_gain = torch.linalg.inv(inv @ gram) if exact else None
            block[layer] = (tags, basis, inv, target, hard_gain)
        result[start] = block
    return result


def continuation_specs(specs, variant):
    """A beta-zero concept is written at the bridge but never part of later solves."""
    return {} if variant == "no_clamp" else {m: s for m, s in specs.items() if s["beta"] > 0}


def clamp(block, cache, specs, t):
    for layer, (tags, basis, inv, target, hard_gain) in block.items():
        state = recurrent_tensor(cache, layer)
        current = inv @ (basis @ state.float().flatten())
        beta = torch.tensor([1 if t == 0 else specs[m]["beta"] for m in tags], device=state.device)
        gap = (target - current) * beta
        if t > 0 and hard_gain is not None:
            gap = hard_gain @ gap
        state.add_((gap @ basis).reshape_as(state).to(state))
        if not torch.isfinite(state).all():
            raise FloatingPointError(f"Invalid clamp on layer {layer}")


@torch.inference_mode()
def generate(model, tok, text, cap, bank, condition):
    specs = condition["concepts"]
    mode = condition["method"]
    ids = prefix(tok, text)
    out = forward(model, ids)
    cache = out.past_key_values
    bridge = tok.encode("\n", add_special_tokens=False)
    if len(bridge) != 1:
        raise ValueError("Falcon requires exactly one newline bridge token")
    phased = phases(bank, specs, condition["lambda"], mode)
    if mode == "falcon_hys":
        variant = condition["variant"]
        after = continuation_specs(specs, variant)
        phased = init_clamps(
            phased if after == specs else phases(bank, after, condition["lambda"], mode),
            cache,
            variant=variant,
            exact=variant != "no_gram"
            and bool(after)
            and all(s["beta"] == 1 for s in after.values()),
        )
        initial = (
            phased[0]
            if after == specs
            else init_clamps(
                phases(
                    bank,
                    {m: {**s, "window": None} for m, s in specs.items()},
                    condition["lambda"],
                    mode,
                ),
                cache,
                variant=variant,
            )[0]
        )
    stops = model.generation_config.eos_token_id
    stop = {tok.eos_token_id, *(stops if isinstance(stops, list) else [stops])}
    tokens = []
    previous = bridge[0]
    with ExitStack() as stack:
        offsets = {}
        if mode == "falcon_caa":
            relevant = {i for b in phased.values() for i in b}

            def make_hook(i):
                def hook(_m, _args, out):
                    if i not in offsets:
                        return out
                    h = out[0] if isinstance(out, tuple) else out
                    assert h.shape[1] == 1
                    h = h + offsets[i].to(h)
                    return (h, *out[1:]) if isinstance(out, tuple) else h

                return hook

            for i in relevant:
                handle = model.model.layers[i].register_forward_hook(make_hook(i))
                stack.callback(handle.remove)
        reason = "length"
        for t in range(cap):
            offsets = phased[max(s for s in phased if s <= t)]
            if mode == "falcon_hys" and (initial if t == 0 else offsets):
                before = snapshot_nonrecurrent(cache) if t == 0 else None
                clamp(initial if t == 0 else offsets, cache, specs, t)
                if before is not None:
                    assert_nonrecurrent_unchanged(before, cache)
            out = forward(model, [previous], cache, len(ids) + t + 1)
            cache = out.past_key_values
            previous = int(out.logits[0, -1].argmax())
            if previous in stop:
                reason = "eos"
                break
            tokens.append(previous)
    return {
        "response": tok.decode(tokens, skip_special_tokens=True).strip(),
        "finish_reason": reason,
        "token_ids": tokens,
    }
