"""Build verified Falcon banks from the frozen Section 4.4 donor pairs."""

import argparse
import json
from pathlib import Path

import torch
from cache import extract_recurrent
from falcon_runtime import SYSTEM, forward, load_runtime, prefix
from preflight_falcon import LAYERS, atomic, sha
from safetensors.torch import load_file, save_file

# Source: article-upload extraction_pairs.jsonl, Qwen recurrent §4.4 release.
DONORS = {
    "N": ("numbered", 256, "ad51b461b4cdb80a7d43eaa0f31001d8c464003a7993dc9b5505e5b30b1f0c49"),
    "F": ("en-fr", 128, "d554238008026b94338e5a1b95f1a4ee660a4a391051b52610c6daa0a27f8738"),
    "T": ("technical", 256, "85b9386bdf824b9659b7a97bd53d06cfa3b547057db69f769422c16fcb535faa"),
    "R": (
        "atheistic_framing-theistic_framing",
        750,
        "3b047bd69299642ce3f1728b65f7c2da559878c937c9bee1225124454c2d0fc7",
    ),
    "P": (
        "binary_framing-probabilistic_framing",
        256,
        "88b685b2913b4e4b83f2d67972ad6e80fb733e918fd8d3d5b3f24cb04faba7ee",
    ),
}
# Frozen intervention strings, not judge rubrics: source/np-donor-manifest.json.
POLES = {
    "N": (
        "Express the answer as a numbered list with at least three substantive numbered items.",
        "Express the answer as continuous prose without list markers or numbering.",
    ),
    "P": (
        "Express uncertainty about the outcomes or claims in the answer, indicating plausible alternatives and limits of confidence.",
        "Express the answer with direct, definite statements, without uncertainty qualifiers.",
    ),
}


def donor_rows(root):
    result = {}
    for tag, (name, n, digest) in DONORS.items():
        path = root / f"{tag}.jsonl"
        if not path.is_file():
            path = root / name / "qwen3.5-9b/gdn/rank1-clamp-rss-20261009/extraction_pairs.jsonl"
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing or wrong SHA-256 for {tag}: {path}")
        rows = [json.loads(line) for line in path.read_bytes().split(b"\n") if line.strip()]
        assert len(rows) == n and all(
            all(
                isinstance(r.get(k), str) and r[k].strip()
                for k in ("user_prompt", "positive_text", "negative_text")
            )
            for r in rows
        )
        result[tag] = rows
    return result


def meta_identity(meta):
    return {
        k: v for k, v in meta.items() if k not in ("path", "requested_model", "declared_revision")
    }


def identity(meta, method, tag):
    return {
        "model": meta_identity(meta),
        "donor_sha256": DONORS[tag][2],
        "pairs": DONORS[tag][1],
        "method": method,
        "tag": tag,
        "system": SYSTEM,
        "layers": list(LAYERS),
        "rank": 1 if method == "falcon_hys" else None,
        "poles": list(POLES.get(tag, ())) if method == "falcon_hys" else [],
        "readout": "assistant-token mean"
        if method == "falcon_caa"
        else "final assistant prefix"
        if tag in POLES
        else "final response token",
        "extractor_sha256": sha(__file__),
        "forward_sha256": sha(Path(__file__).with_name("falcon_runtime.py")),
    }


def direction(root, meta, method, tag, device="cpu"):
    stem = root / method / tag
    file = stem.with_suffix(".safetensors")
    manifest = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    expected_identity = identity(meta, method, tag)
    # e50878a and 3dd0529 used identical readouts and model forward code.
    # Their file hashes differ because the downstream intervention code evolved.
    legacy_hashes = (
        (
            "e750498ca9819dd1976964021dbb3ebe2c2e52680c97176dee80217f2866fe81",
            "9a84cf81561d9cc58bc337f5ab74508321dbd04161f65852f7e4fa72de2f1551",
        ),
        (
            "d688876b3657ea9b81cfff0aced8e1f2f6ff6b62f91c34eeac6abaf991402154",
            "b0d4effe4976075e73d72b0765a293d435eaf7070a3e938148440f33a0bea493",
        ),
    )
    accepted = [expected_identity] + [
        {**expected_identity, "extractor_sha256": extractor, "forward_sha256": forward_sha}
        for extractor, forward_sha in legacy_hashes
    ]
    if manifest.get("identity") not in accepted or manifest.get("sha256") != sha(file):
        raise ValueError(f"Stale/mismatched Falcon direction: {file}")
    tensors = load_file(str(file), device=device)
    expected = (3072,) if method == "falcon_caa" else (1, 24, 128, 256)
    assert set(tensors) == {f"layer_{i}" for i in LAYERS}
    values = {i: tensors[f"layer_{i}"] for i in LAYERS}
    assert all(
        tuple(v.shape) == expected
        and v.dtype == torch.float32
        and torch.isfinite(v).all()
        and v.norm() > 1e-12
        for v in values.values()
    )
    return values


def capture(model, tok, row, polarity, tag, method):
    user = row["user_prompt"]
    if method == "falcon_hys" and tag in POLES:
        ids = prefix(tok, user + "\n" + POLES[tag][polarity])
    else:
        ids = prefix(tok, user)
        answer = tok.encode(
            row[("positive_text", "negative_text")[polarity]], add_special_tokens=False
        )
        assert answer
    if method == "falcon_hys":
        if tag not in POLES:
            ids += answer
        first = forward(model, ids[:-1])
        return extract_recurrent(
            forward(model, ids[-1:], first.past_key_values, len(ids)).past_key_values
        )
    values = {}

    def hook(i):
        def record(_m, _ins, out):
            h = out[0] if isinstance(out, tuple) else out
            values[i] = h[0, len(ids) :].float().mean(0).cpu()

        return record

    handles = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(model.model.layers)]
    try:
        forward(model, ids + answer)
    finally:
        for h in handles:
            h.remove()
    return values


def write_direction(out, meta, method, tag, sums, n):
    tensors = {}
    for i, v in sums.items():
        v = v / n
        if method == "falcon_hys":
            u, s, vh = torch.linalg.svd(v, full_matrices=False)
            v = (u[..., :1] * s[..., :1].unsqueeze(-2)) @ vh[..., :1, :]
        assert torch.isfinite(v).all() and v.norm() > 1e-12
        tensors[f"layer_{i}"] = v.contiguous()
    stem = out / method / tag
    stem.parent.mkdir(parents=True, exist_ok=True)
    target = stem.with_suffix(".safetensors")
    tmp = target.with_suffix(".tmp")
    save_file(tensors, str(tmp))
    tmp.replace(target)
    atomic(
        stem.with_suffix(".json"), {"identity": identity(meta, method, tag), "sha256": sha(target)}
    )
    direction(out, meta, method, tag)


@torch.inference_mode()
def extract(meta, out, banks, resume):
    model = tok = None
    for method in ("falcon_hys", "falcon_caa"):
        for tag, rows in banks.items():
            stem = out / method / tag
            if resume and stem.with_suffix(".json").exists():
                direction(out, meta, method, tag)
                print(f"Reusing {method}/{tag}", flush=True)
                continue
            if model is None:
                model, tok = load_runtime(meta)
            sums = {}
            for j, row in enumerate(rows, 1):
                p = capture(model, tok, row, 0, tag, method)
                n = capture(model, tok, row, 1, tag, method)
                assert set(p) == set(n) == set(LAYERS)
                for i, v in p.items():
                    if i not in sums:
                        sums[i] = v - n[i]
                    else:
                        sums[i].add_(v - n[i])
                if j % 32 == 0 or j == len(rows):
                    print(f"{method}/{tag}: {j}/{len(rows)}", flush=True)
            write_direction(out, meta, method, tag, sums, len(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", type=Path)
    p.add_argument("--donors", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--verify-donors", action="store_true")
    p.add_argument("--verify-vectors", type=Path)
    a = p.parse_args()
    if a.verify_vectors:
        if not a.preflight:
            p.error("--verify-vectors requires --preflight")
        meta = json.loads(a.preflight.read_text(encoding="utf-8"))
        for method in ("falcon_hys", "falcon_caa"):
            for tag in DONORS:
                direction(a.verify_vectors, meta, method, tag)
        print("Verified 10 Falcon vector files against their SHA-256 and model/donor identities.")
        return
    if not a.donors:
        p.error("--donors is required unless verifying existing vectors")
    rows = donor_rows(a.donors)
    if a.verify_donors:
        print({k: len(v) for k, v in rows.items()})
        return
    if not a.preflight or not a.output:
        p.error("--preflight and --output required for extraction")
    extract(json.loads(a.preflight.read_text(encoding="utf-8")), a.output, rows, a.resume)


if __name__ == "__main__":
    main()
