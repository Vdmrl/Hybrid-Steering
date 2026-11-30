"""HyS full direction from the mean GDN state over answer tokens.

Language pairs average every token. Style pairs average the answer after the prompt.
The stored matrix is the raw mean. Steering normalizes it when the direction is loaded.
"""

import json
import sys
import time
from collections import defaultdict

import torch
from model_common import DynamicCache, load, pref, rows, state
from paths import ROOT


def sequences(
    tokenizer, concept: str, shard: int, shards: int
) -> tuple[list[tuple[int, list[int], int]], int]:
    if concept == "ar":
        bank = [json.loads(line) for line in (ROOT / "input" / "ar.jsonl").read_text().splitlines()]
        assert len(bank) == 2000

        def encode(row: dict, field: str) -> tuple[list[int], int]:
            return tokenizer.encode(row[field], add_special_tokens=False), 0
    else:
        bank = rows(concept)
        assert len(bank) == 150

        def encode(row: dict, field: str) -> tuple[list[int], int]:
            prefix = pref(tokenizer, row["user_prompt"])
            enc = tokenizer(
                prefix + row[field].strip(), add_special_tokens=False, return_offsets_mapping=True
            )
            start = next(i for i, (_, end) in enumerate(enc.offset_mapping) if end > len(prefix))
            return enc.input_ids, start

    items = []
    for index, row in enumerate(bank):
        if index % shards != shard:
            continue
        for field, sign in (("positive_text", 1), ("negative_text", -1)):
            ids, start = encode(row, field)
            if start < len(ids):
                items.append((sign, ids, start))
    return items, len(bank)


def stepped_states(model, layers: list[int], token_ids: torch.Tensor, start: int) -> torch.Tensor:
    cache = DynamicCache(config=model.config)
    if start:
        model(
            input_ids=token_ids[:, :start],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
    acc = None
    for t in range(start, token_ids.shape[1]):
        model(
            input_ids=token_ids[:, t : t + 1],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        current = torch.stack([state(cache, layer).float() for layer in layers])
        acc = current if acc is None else acc + current
    count = token_ids.shape[1] - start
    return acc / count


def final_gap(model, layers: list[int], ids: list[int], start: int) -> float:
    tokens = torch.tensor([ids], device="cuda")
    whole = DynamicCache(config=model.config)
    model(input_ids=tokens, past_key_values=whole, use_cache=True, logits_to_keep=1)
    stepped = DynamicCache(config=model.config)
    if start:
        model(
            input_ids=tokens[:, :start],
            past_key_values=stepped,
            use_cache=True,
            logits_to_keep=1,
        )
    for t in range(start, tokens.shape[1]):
        model(
            input_ids=tokens[:, t : t + 1],
            past_key_values=stepped,
            use_cache=True,
            logits_to_keep=1,
        )
    gaps = [
        (state(whole, layer)[0].float() - state(stepped, layer)[0].float()).abs().max().item()
        for layer in layers
    ]
    return max(gaps)


@torch.inference_mode()
def run(concept: str, shard: int, shards: int) -> None:
    destination = ROOT / "weights" / f"mean_{concept}.pt"
    if destination.exists():
        print("MEAN EXISTS", concept, flush=True)
        return
    tokenizer, model, blocks = load()
    layers = [i for i, block in enumerate(blocks) if hasattr(block, "linear_attn")]
    items, n_pairs = sequences(tokenizer, concept, shard, shards)
    gap = final_gap(model, layers, items[0][1], items[0][2])
    print("step-vs-full", concept, shard, round(gap, 6), flush=True)
    if gap > 0.5:
        raise RuntimeError(f"token steps do not match a full forward ({gap})")
    buckets: dict[tuple[int, int], list[tuple[int, list[int]]]] = defaultdict(list)
    for sign, ids, start in items:
        buckets[(len(ids), start)].append((sign, ids))
    matrix = None
    seen = 0
    started = time.monotonic()
    for length, start in sorted(buckets):
        bucket = buckets[(length, start)]
        cursor = 0
        batch = 8
        while cursor < len(bucket):
            piece = bucket[cursor : cursor + batch]
            ids = torch.tensor([item[1] for item in piece], device="cuda")
            try:
                averaged = stepped_states(model, layers, ids, start)
            except torch.OutOfMemoryError:
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                torch.cuda.empty_cache()
                print(concept, "oom-batch", batch, flush=True)
                continue
            if matrix is None:
                matrix = torch.zeros_like(averaged[:, 0])
            for row, (sign, _) in enumerate(piece):
                matrix.add_(averaged[:, row], alpha=sign)
            cursor += len(piece)
            seen += len(piece)
            if seen % 50 < len(piece):
                print(
                    concept,
                    shard,
                    seen,
                    len(items),
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
    partial = ROOT / "weights" / f"mean_{concept}_{shard}.pt"
    temporary = partial.with_suffix(".tmp")
    torch.save({"matrix": matrix.detach().cpu(), "pairs": n_pairs}, temporary)
    temporary.replace(partial)
    if shard != 0:
        print("MEAN SHARD", concept, shard, flush=True)
        return
    parts = []
    for index in range(shards):
        path = ROOT / "weights" / f"mean_{concept}_{index}.pt"
        while not path.exists():
            time.sleep(2)
        parts.append(torch.load(path, map_location="cpu", weights_only=True))
    merged = sum(part["matrix"] for part in parts) / n_pairs
    if not torch.isfinite(merged).all() or not bool((merged.flatten(1).norm(dim=1) > 0).all()):
        raise RuntimeError(f"bad mean state for {concept}")
    temporary = destination.with_suffix(".tmp")
    torch.save({"matrix": merged}, temporary)
    temporary.replace(destination)
    for index in range(shards):
        (ROOT / "weights" / f"mean_{concept}_{index}.pt").unlink(missing_ok=True)
    print("MEAN DONE", concept, tuple(merged.shape), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
