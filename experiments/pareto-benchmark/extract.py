import json
import os
import random
import re
import sys
import time

import torch
from model_common import DynamicCache, hidden, load, pref, rows, state
from paths import ROOT as root


def last_rows(last, blocks) -> torch.Tensor:
    return torch.stack([last[i] for i in range(len(blocks))]).half().cpu()


def extract_style(tokenizer, blocks, layers, last, process, style, destination):
    bank = rows(style)
    assert len(bank) == len({r["pair_id"] for r in bank}) == 150
    res = torch.zeros(len(blocks), 4096, device="cuda")
    mat = torch.zeros(len(layers), 32, 128, 128, device="cuda")
    captured = torch.empty(len(bank), 2, len(blocks), 4096, dtype=torch.float16)
    for row_index, row in enumerate(bank):
        prefix = pref(tokenizer, row["user_prompt"])
        for key, sign in [("negative_text", -1), ("positive_text", 1)]:
            answer = row[key].strip()
            enc = tokenizer(prefix + answer, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc.input_ids
            if style == "numbered":
                start = re.match(r"^\s*1\.[ \t]+", answer).end() if sign == 1 else 0
                word = re.search(r"[A-Za-z0-9]+(?:[’'-][A-Za-z0-9]+)*", answer[start:])
                end = len(prefix) + start + word.end()
                length = next(i + 1 for i, (a, b) in enumerate(enc.offset_mapping) if a < end <= b)
                ids = ids[:length]
            cache = process(ids)
            res.add_(torch.stack([last[i] for i in range(len(blocks))]), alpha=sign)
            captured[row_index, 0 if sign == 1 else 1] = last_rows(last, blocks)
            for n, i in enumerate(layers):
                mat[n].add_(state(cache, i)[0].float(), alpha=sign)
            del cache
    write_weights(res / len(bank), mat / len(bank), layers, destination)
    resid = destination.with_name(f"resid_{style}.pt")
    torch.save(captured, resid)


def pad_batch(
    seqs: list[list[int]], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(seq) for seq in seqs)
    batch = len(seqs)
    ids = torch.full((batch, width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((batch, width), dtype=torch.long, device=device)
    positions = torch.zeros((batch, width), dtype=torch.long, device=device)
    for index, seq in enumerate(seqs):
        length = len(seq)
        ids[index, width - length :] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[index, width - length :] = 1
        positions[index, width - length :] = torch.arange(length, device=device)
    return ids, mask, positions


def forward_padded(model, blocks, layers, seqs: list[list[int]], pad_id: int):
    ids, mask, positions = pad_batch(seqs, pad_id, model.device)
    captured = {}
    hooks = []
    for layer_index, block in enumerate(blocks):

        def capture(module, args, out, idx=layer_index):
            captured[idx] = hidden(out)[:, -1].float()

        hooks.append(block.register_forward_hook(capture))
    cache = DynamicCache(config=model.config)
    model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=positions,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    for hook in hooks:
        hook.remove()
    residual = torch.stack([captured[i] for i in range(len(blocks))], dim=1)
    recurrent = torch.stack([state(cache, i).float() for i in layers], dim=1)
    return residual, recurrent


def extract_language_batched(
    tokenizer,
    model,
    blocks,
    layers,
    bank,
    text,
    language: str,
    batch_size: int,
    shard: int,
    shards: int,
):
    selected = [j for j in range(len(bank)) if j % shards == shard]
    items = []
    for pair_index in selected:
        row = bank[pair_index]
        for side, (field, sign) in enumerate((("positive_text", 1), ("negative_text", -1))):
            ids = tokenizer.encode(text(row, field), add_special_tokens=False)
            items.append((pair_index, side, sign, ids))
    items.sort(key=lambda item: len(item[3]))
    print(language, "shard", shard, "sequences", len(items), "batch", batch_size, flush=True)
    residual_sum = torch.zeros(len(blocks), 4096, device="cuda")
    matrix_sum = torch.zeros(len(layers), 32, 128, 128, device="cuda")
    captured = torch.empty(len(selected), 2, len(blocks), 4096, dtype=torch.float16)
    order = {pair_index: local for local, pair_index in enumerate(selected)}
    started = time.monotonic()
    cursor = 0
    size = batch_size
    seen = 0
    reported = 0
    while cursor < len(items):
        piece = items[cursor : cursor + size]
        try:
            residual, recurrent = forward_padded(
                model, blocks, layers, [item[3] for item in piece], tokenizer.pad_token_id
            )
        except torch.OutOfMemoryError:
            if size == 1:
                raise
            size = max(1, size // 2)
            torch.cuda.empty_cache()
            print(language, "oom-batch", size, flush=True)
            continue
        seen_now = seen
        for row_index, (pair_index, side, sign, _) in enumerate(piece):
            residual_sum.add_(residual[row_index], alpha=sign)
            matrix_sum.add_(recurrent[row_index], alpha=sign)
            captured[order[pair_index], side] = residual[row_index].half().cpu()
            if side == 1:
                seen_now += 1
        cursor += len(piece)
        seen = seen_now
        if seen // 100 != reported // 100 or cursor == len(items):
            print(
                language,
                shard,
                seen,
                round(time.monotonic() - started, 1),
                "batch",
                size,
                flush=True,
            )
            reported = seen
    return residual_sum, matrix_sum, captured, selected


def store_partial(language: str, shard: int, residual_sum, matrix_sum, captured, selected) -> None:
    path = root / "weights" / f"partial_{language}_{shard}.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(
        dict(
            residual=residual_sum.detach().cpu(),
            matrix=matrix_sum.detach().cpu(),
            captured=captured,
            index=torch.tensor(selected),
        ),
        temporary,
    )
    temporary.replace(path)


def merge_partials(language: str, shards: int, layers, bank_size: int) -> None:
    parts = []
    for shard in range(shards):
        path = root / "weights" / f"partial_{language}_{shard}.pt"
        while not path.exists():
            time.sleep(2)
        parts.append(torch.load(path, map_location="cpu", weights_only=True))
    residual = sum(part["residual"] for part in parts)
    matrix = sum(part["matrix"] for part in parts)
    captured = torch.empty(bank_size, 2, residual.shape[0], 4096, dtype=torch.float16)
    covered = torch.zeros(bank_size, dtype=torch.bool)
    for part in parts:
        captured[part["index"]] = part["captured"]
        covered[part["index"]] = True
    if not bool(covered.all()):
        raise RuntimeError(f"incomplete {language} extraction")
    write_weights(
        (residual / bank_size).cuda(),
        (matrix / bank_size).cuda(),
        layers,
        root / "weights" / f"{language}.pt",
    )
    torch.save(captured, root / "weights" / f"resid_{language}.pt")
    for shard in range(shards):
        (root / "weights" / f"partial_{language}_{shard}.pt").unlink(missing_ok=True)


def write_weights(res, mat, layers, path):
    assert torch.isfinite(mat).all() and torch.isfinite(res).all() and (res.norm(dim=1) > 0).all()
    us = []
    rights = []
    for x in mat:
        u, s, v = torch.linalg.svd(x, full_matrices=False, driver="gesvdj")
        us.append(u[:, :, 0])
        rights.append(s[:, 0, None] * v[:, 0])
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            layers=layers,
            residual=res.cpu(),
            matrix=mat.cpu(),
            u=torch.stack(us).cpu(),
            right=torch.stack(rights).cpu(),
        ),
        tmp,
    )
    tmp.replace(path)


@torch.inference_mode()
def run(language, style, part="both"):
    tokenizer, model, blocks = load()
    layers = [i for i, b in enumerate(blocks) if hasattr(b, "linear_attn")]
    last = {}
    for i, b in enumerate(blocks):

        def capture(module, args, out, idx=i):
            last[idx] = hidden(out)[0, -1].float()

        b.register_forward_hook(capture)

    def process(ids):
        cache = DynamicCache(config=model.config)
        model(
            input_ids=torch.tensor([ids], device="cuda"),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        return cache

    bank = [
        json.loads(line) for line in (root / "input" / f"{language}.jsonl").read_text().splitlines()
    ]
    assert len(bank) == len({x["pair_id"] for x in bank}) == 2000

    def text(row, field):
        s = row[field]
        return s.removesuffix("\n") if language == "hi" else s

    path = root / "weights" / f"{language}.pt"
    batch_size = int(os.environ.get("HYBRID_BENCH_EXTRACT_BATCH", "1"))
    shard = int(os.environ.get("HYBRID_BENCH_EXTRACT_SHARD", "0"))
    shards = int(os.environ.get("HYBRID_BENCH_EXTRACT_SHARDS", "1"))
    if part != "style" and not path.exists():
        if batch_size > 1:
            residual_sum, matrix_sum, captured, selected = extract_language_batched(
                tokenizer,
                model,
                blocks,
                layers,
                bank,
                text,
                language,
                batch_size,
                shard,
                shards,
            )
            store_partial(language, shard, residual_sum, matrix_sum, captured, selected)
            if shard != 0:
                print("EXTRACT SHARD", language, shard, flush=True)
                return
            merge_partials(language, shards, layers, len(bank))
        else:
            started = time.monotonic()
            res = torch.zeros(len(blocks), 4096, device="cuda")
            mat = torch.zeros(len(layers), 32, 128, 128, device="cuda")
            captured = torch.empty(len(bank), 2, len(blocks), 4096, dtype=torch.float16)
            for j, r in enumerate(bank):
                for side, (field, sign) in enumerate([("positive_text", 1), ("negative_text", -1)]):
                    ids = tokenizer.encode(text(r, field), add_special_tokens=False)
                    cache = process(ids)
                    res.add_(torch.stack([last[i] for i in range(len(blocks))]), alpha=sign)
                    captured[j, side] = last_rows(last, blocks)
                    for n, k in enumerate(layers):
                        mat[n].add_(state(cache, k)[0].float(), alpha=sign)
                    del cache
                if (j + 1) % 100 == 0:
                    print(language, j + 1, round(time.monotonic() - started, 1), flush=True)
            write_weights(res / len(bank), mat / len(bank), layers, path)
            torch.save(captured, root / "weights" / f"resid_{language}.pt")
    style_file = root / "weights" / f"{style}.pt"
    if part != "language" and not style_file.exists():
        extract_style(tokenizer, blocks, layers, last, process, style, style_file)
    sides = []
    if part != "style":
        sides.append((language, bank))
    if part != "language":
        sides.append((style, rows(style)))
    for k, src in sides:
        norms = []
        for r in random.Random(261126).sample(src, 16):
            prefix = "" if k == language else pref(tokenizer, r["user_prompt"])
            content = text(r, "negative_text") if k == language else r["negative_text"]
            enc = tokenizer(prefix + content, add_special_tokens=False, return_offsets_mapping=True)
            ix = [i for i, (a, b) in enumerate(enc.offset_mapping) if b > len(prefix)]
            for frac in (0.125, 0.375, 0.625, 0.875):
                cache = process(enc.input_ids[: ix[min(len(ix) - 1, int(len(ix) * frac))] + 1])
                norms.append(
                    [
                        float(torch.stack([last[i].norm() for i in range(len(blocks))]).mean()),
                        float(torch.stack([state(cache, i).float().norm() for i in layers]).mean()),
                    ]
                )
        p = root / "weights" / f"norm_{k}.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(norms))
        tmp.replace(p)
    print("EXTRACT DONE", language, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
