"""Falcon-H1 rank-1 Mamba steering for the November selection protocol.

After each native Mamba step the clamp replaces the key-side projection:

    M <- M (I - w w^T) + c σ u w^T

``w`` is the unit right singular vector (state axis, the key). ``u`` is the unit
left singular vector. ``c * reference`` is the coefficient in front of ``u w^T``,
with ``reference`` the mean Mamba-state norm from the Qwen benchmark's norm set.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import time
from pathlib import Path

import torch
from torch.nn.functional import pad
from transformers import AutoModelForCausalLM, AutoTokenizer

RUN = Path(os.environ["FALCON_RUN"])
MODEL = os.environ["FALCON_MODEL"]
AR_PATH = Path(os.environ["FALCON_AR"])
TECHNICAL_PATH = Path(os.environ["FALCON_TECHNICAL"])
MEMORY_FRACTION = float(os.environ.get("FALCON_MEMORY_FRACTION", "0.2"))
SCALES = (0.12, 0.32, 0.8)


def clamp_mamba(state: torch.Tensor, u: torch.Tensor, w: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """Replace ``M w`` with ``gain * u``. Columns orthogonal to ``w`` stay."""
    key = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    value = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    along = torch.einsum("bhds,hs->bhd", state, key)
    target = gain[:, None] * value
    removed = state - torch.einsum("bhd,hs->bhds", along, key)
    return removed + torch.einsum("hd,hs->hds", target, key)


def add_mamba(state: torch.Tensor, u: torch.Tensor, w: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """Add ``gain * u w^T`` on the key axis."""
    key = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    value = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return state + torch.einsum("hd,hs->hds", gain[:, None] * value, key)


def check() -> None:
    generator = torch.Generator().manual_seed(0)
    state = torch.randn(2, 3, 4, 5, generator=generator)
    value = torch.nn.functional.normalize(torch.randn(3, 4, generator=generator), dim=-1)
    key = torch.nn.functional.normalize(torch.randn(3, 5, generator=generator), dim=-1)
    gain = torch.tensor([0.3, 1.2, -0.4])
    edited = clamp_mamba(state, value, key, gain)
    got = torch.einsum("bhds,hs->bhd", edited, key)
    want = gain[None, :, None] * value[None]
    torch.testing.assert_close(got, want.expand_as(got), atol=1e-5, rtol=1e-5)
    orthogonal = torch.randn(3, 5, generator=generator)
    orthogonal = orthogonal - (orthogonal * key).sum(-1, keepdim=True) * key
    delta = torch.einsum("bhds,hs->bhd", edited - state, orthogonal)
    torch.testing.assert_close(delta, torch.zeros_like(delta), atol=1e-4, rtol=1e-4)
    print("CLAMP CHECK OK", flush=True)


def _limit_memory() -> None:
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _park_tied_embeddings(model) -> None:
    """Keep the tied vocabulary matrix on CPU. It is about 0.7 GiB and is only a lookup plus the final projection."""
    embed = model.model.embed_tokens
    head = model.lm_head
    embed.to("cpu")
    head.to("cpu")

    def inputs_to_cpu(_module, args):
        return tuple(arg.to("cpu") if torch.is_tensor(arg) else arg for arg in args)

    def output_to_cuda(_module, _args, output):
        if torch.is_tensor(output):
            return output.to("cuda")
        return output

    embed.register_forward_pre_hook(inputs_to_cpu)
    embed.register_forward_hook(output_to_cuda)
    head.register_forward_pre_hook(inputs_to_cpu)
    head.register_forward_hook(output_to_cuda)
    torch.cuda.empty_cache()


def load():
    _limit_memory()
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map={"": "cuda:0"}
    ).eval()
    _park_tied_embeddings(model)
    return tokenizer, model


def pref(tokenizer, question: str) -> str:
    return tokenizer.apply_chat_template(
        [dict(role="user", content=question)],
        tokenize=False,
        add_generation_prompt=True,
    )


def _recurrent(layer):
    store = getattr(layer, "recurrent_states", None)
    if isinstance(store, dict):
        store = next(iter(store.values()), None)
    if isinstance(store, torch.Tensor):
        return store
    if isinstance(store, (list, tuple)) and store:
        return store[0]
    return None


def _layer_states(cache) -> list[tuple[int, torch.Tensor]]:
    found = []
    for index, layer in enumerate(cache.layers):
        tensor = _recurrent(layer)
        if tensor is not None:
            found.append((index, tensor))
    if not found:
        raise RuntimeError("Falcon cache has no Mamba state")
    return found


def _capture(model, sequences: list[list[int]]) -> torch.Tensor:
    out = model(
        input_ids=torch.tensor(sequences, device="cuda"),
        use_cache=True,
        logits_to_keep=1,
    )
    tensors = [_recurrent(layer) for layer in out.past_key_values.layers]
    tensors = [tensor for tensor in tensors if tensor is not None]
    if not tensors:
        raise RuntimeError("Falcon forward returned no Mamba state")
    return torch.stack([tensor.float() for tensor in tensors], dim=1)


def _rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != len({row["pair_id"] for row in rows}):
        raise RuntimeError(f"duplicate pair ids in {path}")
    return rows


def _accumulate(model, tokenizer, rows: list[dict], kind: str, shard: int, shards: int) -> None:
    destination = RUN / "weights" / (f"{kind}.{shard}.pt" if shards > 1 else f"{kind}.pt")
    destination.parent.mkdir(parents=True, exist_ok=True)
    running = None
    grouped: dict[int, list[tuple[int, list[int]]]] = {}
    selected = 0
    for index, row in enumerate(rows):
        if shards > 1 and index % shards != shard:
            continue
        selected += 1
        for sign, field in ((1, "positive_text"), (-1, "negative_text")):
            text = row[field] if kind == "ar" else pref(tokenizer, row["user_prompt"]) + row[field].strip()
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                raise RuntimeError(f"empty {kind} text at pair {row['pair_id']}")
            grouped.setdefault(len(ids), []).append((sign, ids))
    if running is None:
        probe = next(iter(grouped.values()))[0][1]
        probe_state = _capture(model, [probe])
        running = torch.zeros_like(probe_state[0])
    started = time.monotonic()
    seen = 0
    batch = 2
    for ids_len, group in grouped.items():
        del ids_len
        cursor = 0
        while cursor < len(group):
            part = group[cursor : cursor + batch]
            try:
                states = _capture(model, [ids for _, ids in part])
            except torch.OutOfMemoryError:
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                torch.cuda.empty_cache()
                continue
            for (sign, _), state in zip(part, states):
                running += sign * state
            cursor += len(part)
            seen += len(part)
            if seen % 200 < len(part):
                print(kind, shard, seen, round(time.monotonic() - started, 1), flush=True)
    if shards > 1:
        _save(
            destination,
            dict(sum=running.cpu(), count=selected, done=len(rows), layers=running.shape[0]),
        )
    else:
        _factors(running / selected, destination)
    print("EXTRACT DONE", kind, shard, selected, flush=True)


def _save(path: Path, payload) -> None:
    tmp = path.with_suffix(".tmp")
    if isinstance(payload, dict) and "sum" in payload:
        torch.save(payload, tmp)
    else:
        tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def _factors(mean: torch.Tensor, path: Path) -> None:
    if not torch.isfinite(mean).all():
        raise RuntimeError(f"non-finite direction for {path}")
    lefts = []
    rights = []
    scales = []
    for layer in mean:
        left, singular, right = torch.linalg.svd(layer.float().cpu(), full_matrices=False)
        lefts.append(left[:, :, 0].contiguous())
        rights.append(right[:, 0, :].contiguous())
        scales.append(singular[:, 0].contiguous())
    torch.save(
        dict(
            u=torch.stack(lefts),
            w=torch.stack(rights),
            sigma=torch.stack(scales),
        ),
        path.with_suffix(".tmp"),
    )
    path.with_suffix(".tmp").replace(path)


def merge_ar() -> None:
    shards = int(os.environ.get("FALCON_SHARDS", "2"))
    parts = [
        torch.load(RUN / "weights" / f"ar.{shard}.pt", weights_only=True) for shard in range(shards)
    ]
    count = sum(int(part["count"]) for part in parts)
    if count != 2000:
        raise RuntimeError(f"Arabic shards cover {count} pairs, expected 2000")
    mean = sum(part["sum"] for part in parts) / count
    _factors(mean, RUN / "weights" / "ar.pt")
    print("MERGE AR", tuple(mean.shape), flush=True)


def norms() -> None:
    tokenizer, model = load()
    observed = {}
    for kind, path, expected in (("ar", AR_PATH, 2000), ("technical", TECHNICAL_PATH, 150)):
        rows = _rows(path)
        if len(rows) != expected:
            raise RuntimeError(f"{kind} has {len(rows)} pairs, expected {expected}")
        observed[kind] = _norm_values(tokenizer, model, rows, kind)
        destination = RUN / "weights" / f"norm_{kind}.json"
        _save(destination, observed[kind])
    flat = [value for kind in ("ar", "technical") for value in observed[kind]]
    _save(RUN / "weights" / "reference.json", dict(mamba=sum(flat) / len(flat), n=len(flat)))
    print("NORMS", sum(flat) / len(flat), len(flat), flush=True)


def _norm_values(tokenizer, model, rows: list[dict], kind: str) -> list[float]:
    sample = random.Random(261126).sample(rows, 16)
    values = []
    for row in sample:
        prefix = "" if kind == "ar" else pref(tokenizer, row["user_prompt"])
        content = row["negative_text"] if kind == "ar" else row["negative_text"].strip()
        encoded = tokenizer(prefix + content, add_special_tokens=False, return_offsets_mapping=True)
        answer = [i for i, (_start, end) in enumerate(encoded.offset_mapping) if end > len(prefix)]
        if not answer:
            raise RuntimeError(f"norm text has no answer tokens for {kind}")
        for frac in (0.125, 0.375, 0.625, 0.875):
            stop = answer[min(len(answer) - 1, int(len(answer) * frac))] + 1
            state = _capture(model, [encoded.input_ids[:stop]])
            values.append(float(state.flatten(2).norm(dim=-1).mean()))
    return values


def extract_ar(shard: int, shards: int) -> None:
    rows = _rows(AR_PATH)
    if len(rows) != 2000:
        raise RuntimeError(f"Arabic bank has {len(rows)} pairs")
    tokenizer, model = load()
    if shard == 0:
        smoke(tokenizer, model)
    _accumulate(model, tokenizer, rows, "ar", shard, shards)


def extract_technical() -> None:
    rows = _rows(TECHNICAL_PATH)
    if len(rows) != 150:
        raise RuntimeError(f"technical bank has {len(rows)} pairs")
    tokenizer, model = load()
    _accumulate(model, tokenizer, rows, "technical", 0, 1)


class Editor:
    def __init__(self, model, reference: float, factors: dict):
        self.model = model
        self.reference = reference
        self.u = factors["u"]
        self.w = factors["w"]
        self.sigma = factors["sigma"]
        self.layers = range(self.u.shape[0])

    def gain(self, scale: float) -> torch.Tensor:
        weight = torch.where(self.sigma > 1e-8, torch.ones_like(self.sigma), torch.zeros_like(self.sigma))
        return (scale * self.reference) * weight

    def edit(self, cache, scale: float, mode: str) -> None:
        if scale == 0:
            return
        found = _layer_states(cache)
        if len(found) != self.u.shape[0]:
            raise RuntimeError(f"{len(found)} Mamba layers, direction has {self.u.shape[0]}")
        gain = self.gain(scale).to(found[0][1].device)
        value = self.u.to(found[0][1].device)
        key = self.w.to(found[0][1].device)
        for position, (_index, tensor) in enumerate(found):
            current = tensor.float()
            updated = (
                clamp_mamba(current, value[position], key[position], gain[position])
                if mode == "clamp"
                else add_mamba(current, value[position], key[position], gain[position])
            )
            tensor.copy_(updated.to(dtype=tensor.dtype))

    def initial(self, scale: float, batch: int) -> list[torch.Tensor]:
        gain = self.gain(scale)
        device = self.u.device
        return [
            torch.einsum("hd,hs->hds", gain[index, :, None] * self.u[index], self.w[index])
            .unsqueeze(0)
            .expand(batch, -1, -1, -1)
            .contiguous()
            .to(device)
            for index in self.layers
        ]


@contextlib.contextmanager
def _initial_state(states: list[torch.Tensor]):
    import transformers.models.falcon_h1.modeling_falcon_h1 as modeling

    original = modeling.mamba2_chunk_scan
    cursor = {"i": 0}

    def wrapped(*args, **kwargs):
        if kwargs.get("initial_states") is None:
            kwargs["initial_states"] = states[cursor["i"]]
            cursor["i"] += 1
        return original(*args, **kwargs)

    modeling.mamba2_chunk_scan = wrapped
    try:
        yield cursor
    finally:
        modeling.mamba2_chunk_scan = original


def _forward(model, ids: list[int], cache=None):
    past = 0 if cache is None else int(cache.get_seq_length())
    length = past + len(ids)
    mask = torch.ones(1, length, device="cuda", dtype=torch.long)
    position = torch.arange(past, past + len(ids), device="cuda")[None]
    out = model(
        input_ids=torch.tensor([ids], device="cuda"),
        past_key_values=cache,
        attention_mask=mask,
        position_ids=position,
        use_cache=True,
        logits_to_keep=1,
    )
    return out.past_key_values, out.logits[0, -1].float()


def prefill(model, editor: Editor, ids: list[int], scope: str, method: str, scale: float):
    if method == "base" or scale == 0:
        return _forward(model, ids)
    if method == "rank1" and scope == "prompt":
        with _initial_state(editor.initial(scale, 1)):
            cache, logits = _forward(model, ids)
        return cache, logits
    if method == "rank1":
        cache, _logits = _forward(model, ids[:-1])
        editor.edit(cache, scale, "add")
        return _forward(model, ids[-1:], cache)
    if scope == "prompt":
        cache, logits = None, None
        for end in range(1, len(ids) + 1):
            cache, logits = _forward(model, ids[end - 1 : end], cache)
            editor.edit(cache, scale, "clamp")
        return cache, logits
    cache, _logits = _forward(model, ids[:-1])
    cache, logits = _forward(model, ids[-1:], cache)
    editor.edit(cache, scale, "clamp")
    return cache, logits


def _cat_state(caches, index: int, name: str) -> None:
    dest = caches[0].layers[index]
    store = getattr(dest, name, None)
    if isinstance(store, torch.Tensor):
        setattr(dest, name, torch.cat([getattr(cache.layers[index], name) for cache in caches], 0))
        return
    if isinstance(store, dict):
        keys = list(store)
    elif isinstance(store, (list, tuple)) and store:
        keys = range(len(store))
    else:
        return
    for key in keys:
        store[key] = torch.cat([getattr(cache.layers[index], name)[key] for cache in caches], 0)


def _combine(caches, lengths: list[int]):
    width = max(lengths)
    dest = caches[0]
    for index, layer in enumerate(dest.layers):
        _cat_state(caches, index, "conv_states")
        _cat_state(caches, index, "recurrent_states")
        if not isinstance(getattr(layer, "keys", None), torch.Tensor):
            continue
        for name in ("keys", "values"):
            setattr(
                layer,
                name,
                torch.cat(
                    [
                        pad(getattr(cache.layers[index], name), (0, 0, width - length, 0))
                        for cache, length in zip(caches, lengths)
                    ],
                    0,
                ),
            )
    return dest


def generate(model, tokenizer, editor: Editor, prompts: list[str], scope: str, method: str, scale: float, cap: int):
    encoded = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in prompts]
    if any(len(ids) < 2 for ids in encoded):
        raise RuntimeError("Falcon prompts need at least two tokens")
    caches = []
    logits = []
    for ids in encoded:
        cache, scores = prefill(model, editor, ids, scope, method, scale)
        caches.append(cache)
        logits.append(scores)
    cache = _combine(caches, [len(ids) for ids in encoded])
    scores = torch.stack(logits)
    lengths = torch.tensor([len(ids) for ids in encoded], device="cuda")
    width = int(lengths.max())
    batch = len(encoded)
    tokens = torch.empty((batch, cap), dtype=torch.long, device="cuda")
    mask = torch.ones((batch, width + cap), device="cuda", dtype=torch.long)
    mask[:, :width] = torch.arange(width, device="cuda")[None, :] >= width - lengths[:, None]
    eos = set(tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, list) else [tokenizer.eos_token_id])
    eos.update(model.generation_config.eos_token_id or [])
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos.add(im_end)
    done = torch.zeros(batch, dtype=torch.bool, device="cuda")
    last = 0
    for step in range(cap):
        nxt = scores.argmax(-1)
        tokens[:, step] = nxt
        done |= torch.isin(nxt, torch.tensor(sorted(eos), device="cuda"))
        last = step
        if step + 1 == cap or step % 8 == 7 and bool(done.all()):
            break
        if method == "clamp" and scale:
            editor.edit(cache, scale, "clamp")
        position = (lengths + step)[:, None]
        out = model(
            input_ids=nxt[:, None],
            past_key_values=cache,
            attention_mask=mask[:, : width + step + 1],
            position_ids=position,
            use_cache=True,
            logits_to_keep=1,
        )
        cache, scores = out.past_key_values, out.logits[:, -1].float()
    rows = []
    for ids in tokens[:, : last + 1].tolist():
        stop = next((n for n, token in enumerate(ids) if token in eos), len(ids))
        rows.append(
            dict(
                text=tokenizer.decode(ids[:stop], skip_special_tokens=True),
                tokens=stop,
                capped=stop == cap,
            )
        )
    return rows


def smoke(tokenizer, model) -> None:
    ids = tokenizer.encode("The capital of France is", add_special_tokens=False)
    cache, _logits = _forward(model, ids[:1])
    found = _layer_states(cache)
    _index, state = found[0]
    layers, _batch, heads, value_dim, key_dim = (len(found), *state.shape)
    factors = dict(
        u=torch.zeros(layers, heads, value_dim, device="cuda"),
        w=torch.zeros(layers, heads, key_dim, device="cuda"),
        sigma=torch.ones(layers, heads, device="cuda"),
    )
    factors["u"][..., 0] = 1
    factors["w"][..., 0] = 1
    editor = Editor(model, 1.0, factors)
    editor.edit(cache, 1.0, "clamp")
    _index, state = _layer_states(cache)[0]
    got = torch.einsum("bhds,hs->bhd", state.float(), editor.w[0].to(state.device))
    torch.testing.assert_close(got, editor.u[0].to(state.device).unsqueeze(0), atol=2e-2, rtol=2e-2)
    cache, scores = _forward(model, ids[1:2], cache)
    if cache.get_seq_length() != 2 or not torch.isfinite(scores).all():
        raise RuntimeError(f"second token did not advance the cache ({cache.get_seq_length()})")
    with _initial_state(editor.initial(1.0, 1)) as cursor:
        _cache, scores = _forward(model, ids)
    if cursor["i"] != layers or not torch.isfinite(scores).all():
        raise RuntimeError(f"rank-1 prefill used {cursor['i']} scans, expected {layers}")
    print("SMOKE OK", layers, tuple(state.shape), flush=True)


def work(slot: int) -> None:
    import sqlite3

    db = sqlite3.connect(RUN / "queue.sqlite", timeout=60, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("update jobs set status='pending' where slot=? and status='running'", (slot,))
    tokenizer, model = load()
    reference = json.loads((RUN / "weights" / "reference.json").read_text())["mamba"]
    loaded = {}

    def editor_for(concept: str) -> Editor:
        if concept not in loaded:
            factors = torch.load(RUN / "weights" / f"{concept}.pt", map_location="cuda", weights_only=True)
            loaded[concept] = Editor(model, reference, factors)
        return loaded[concept]

    sets = {path.stem: json.loads(path.read_text()) for path in (RUN / "sets").glob("*.json")}
    while not (RUN / "COMPLETE").exists():
        db.execute("BEGIN IMMEDIATE")
        job = db.execute(
            "select * from jobs where status='pending' order by stage desc, ord limit 1"
        ).fetchone()
        if job:
            db.execute("update jobs set status='running', slot=? where id=?", (slot, job["id"]))
        db.commit()
        if not job:
            time.sleep(4)
            continue
        path = RUN / "results" / f"{job['id']}.json"
        try:
            if not path.exists():
                scope, method, _layer, scale = json.loads(job["cfg"])
                rows = sets[job["suite"]][job["lo"] : job["hi"]]
                editor = editor_for("technical" if job["k"] == "base" else job["k"])
                prompts = []
                for row in rows:
                    if job["suite"] == "humaneval":
                        prompts.append(row["prompt"])
                    else:
                        prompts.append(pref(tokenizer, row["prompt"]))
                started = time.monotonic()
                answers = generate(model, tokenizer, editor, prompts, scope, method, scale, job["cap"])
                for row, answer in zip(rows, answers):
                    answer["id"] = row["id"]
                payload = dict(
                    cfg=json.loads(job["cfg"]),
                    k=job["k"],
                    suite=job["suite"],
                    rows=answers,
                    seconds=time.monotonic() - started,
                )
                _save_json(path, payload)
                elapsed = payload["seconds"]
            else:
                elapsed = json.loads(path.read_text())["seconds"]
            db.execute("update jobs set status='generated', secs=? where id=?", (elapsed, job["id"]))
            print("DONE", job["id"], job["k"], job["cfg"], round(elapsed, 1), flush=True)
        except Exception:
            import traceback

            traceback.print_exc()
            db.execute("update jobs set status='pending' where id=?", (job["id"],))
            time.sleep(8)


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False))
    tmp.replace(path)


if __name__ == "__main__":
    import sys

    command = sys.argv[1]
    if command == "check":
        check()
    elif command == "extract-ar":
        extract_ar(int(sys.argv[2]), int(sys.argv[3]))
    elif command == "merge-ar":
        merge_ar()
    elif command == "extract-technical":
        extract_technical()
    elif command == "norms":
        norms()
    elif command == "work":
        work(int(sys.argv[2]))
    else:
        raise SystemExit(f"unknown command {command}")
