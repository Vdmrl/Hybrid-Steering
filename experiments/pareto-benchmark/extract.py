import json
import random
import re
import sys
import time

import torch
from model_common import DynamicCache, hidden, load, pref, rows, state
from paths import ROOT as root


def extract_style(tokenizer, blocks, layers, last, process, style, destination):
    bank = rows(style)
    assert len(bank) == len({r["pair_id"] for r in bank}) == 150
    res = torch.zeros(len(blocks), 4096, device="cuda")
    mat = torch.zeros(len(layers), 32, 128, 128, device="cuda")
    for row in bank:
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
            for n, i in enumerate(layers):
                mat[n].add_(state(cache, i)[0].float(), alpha=sign)
            del cache
    write_weights(res / len(bank), mat / len(bank), layers, destination)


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
def run(language, style):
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
    if not path.exists():
        started = time.monotonic()
        res = torch.zeros(len(blocks), 4096, device="cuda")
        mat = torch.zeros(len(layers), 32, 128, 128, device="cuda")
        for j, r in enumerate(bank):
            for field, sign in [("positive_text", 1), ("negative_text", -1)]:
                ids = tokenizer.encode(text(r, field), add_special_tokens=False)
                cache = process(ids)
                res.add_(torch.stack([last[i] for i in range(len(blocks))]), alpha=sign)
                for n, k in enumerate(layers):
                    mat[n].add_(state(cache, k)[0].float(), alpha=sign)
                del cache
            if (j + 1) % 100 == 0:
                print(language, j + 1, round(time.monotonic() - started, 1), flush=True)
        write_weights(res / len(bank), mat / len(bank), layers, path)
    style_file = root / "weights" / f"{style}.pt"
    if not style_file.exists():
        extract_style(tokenizer, blocks, layers, last, process, style, style_file)
    for k, src in [(language, bank), (style, rows(style))]:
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
