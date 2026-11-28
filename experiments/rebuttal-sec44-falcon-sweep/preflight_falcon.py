"""Resolve weights only on explicit execution; validate the historical Mamba fallback."""

import argparse
import hashlib
import inspect
import json
import re
import textwrap
from pathlib import Path

from runtime_compat import install_falcon_memory_fix, install_falcon_norm_fix

MODEL = "tiiuae/Falcon-H1-7B-Instruct"
REVISION = "41e72f27effbab80cd45b6e884688452253a3686"
TRANSFORMERS = "5.14.1"
FORMULA = "36f2451a78fa1c5691ba896a4401263817646a72c5a1a8bf056aa9e8c1ad2479"
LAYERS = tuple(range(44))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def implementation():
    import transformers
    from transformers.models.falcon_h1 import modeling_falcon_h1 as m

    source = textwrap.dedent(inspect.getsource(m.FalconH1Mixer.torch_forward))
    if (
        transformers.__version__ != TRANSFORMERS
        or hashlib.sha256(source.encode()).hexdigest() != FORMULA
    ):
        raise RuntimeError(
            f"Falcon requires transformers=={TRANSFORMERS} with torch_forward SHA-256 {FORMULA}; reinstall requirements_falcon.txt"
        )
    # Keep the audited einsum fallback, never silently route through a native CUDA kernel.
    m.is_fast_path_available = False
    return m


def attach(model, n=44):
    implementation()
    try:
        info = install_falcon_memory_fix(model)
        hooks = install_falcon_norm_fix(model)
    except (AssertionError, AttributeError, TypeError) as exc:
        raise RuntimeError(
            f"Unable to install Falcon patch under transformers=={TRANSFORMERS}"
        ) from exc
    if info["layers"] != n or hooks != n:
        raise RuntimeError(
            f"Expected {n} patched Falcon mixers and norm hooks, got {info['layers']} / {hooks}"
        )
    return info


def resolve(model, revision=None):
    from huggingface_hub import snapshot_download

    p = Path(model)
    local = p.is_dir()
    if not local:
        if model != MODEL and revision is None:
            raise ValueError("Custom HF ID requires --revision")
        p = Path(
            snapshot_download(
                model,
                revision=revision or REVISION,
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja", "*.txt"],
            )
        )
    p = p.resolve()
    found = p.name if re.fullmatch("[0-9a-f]{40}", p.name) else None
    if local and found and revision and found != revision:
        raise ValueError("Local snapshot directory disagrees with --revision")
    names = sorted(
        x for x in p.iterdir() if x.is_file() and x.suffix in {".json", ".jinja", ".model", ".txt"}
    )
    weights = sorted(p.glob("*.safetensors"))
    index = p / "model.safetensors.index.json"
    if not weights or (
        index.exists()
        and set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        != {x.name for x in weights}
    ):
        raise ValueError(f"Incomplete Falcon safetensors snapshot: {p}")
    if not found:
        # Local copy has no resolvable commit; hash its actual weights once.
        inventory = {}
        for path in weights:
            with path.open("rb") as f:
                inventory[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    else:
        inventory = {x.name: x.stat().st_size for x in weights}
    return p, {
        "requested_model": model,
        "resolved_revision": found,
        "declared_revision": revision,
        "config_sha256": sha(p / "config.json"),
        "metadata_sha256": {x.name: sha(x) for x in names},
        "weight_inventory": inventory,
    }


def config(path):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if (
        cfg.model_type != "falcon_h1"
        or cfg.num_hidden_layers != 44
        or cfg.hidden_size != 3072
        or cfg.attn_layer_indices is not None
    ):
        raise ValueError("Expected Falcon-H1-7B, 44 hybrid blocks, hidden size 3072")
    cfg.mamba_chunk_size = 32
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision")
    p.add_argument("--output", type=Path)
    p.add_argument("--source-only", action="store_true", help="CPU; no model resolution/download")
    a = p.parse_args()
    implementation()
    if a.source_only:
        print(f"Transformers {TRANSFORMERS}: historical Falcon source digest matches")
        return
    if a.output is None:
        p.error("--output required")
    from accelerate import init_empty_weights
    from transformers import AutoModelForCausalLM

    path, meta = resolve(a.model, a.revision)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config(path))
    meta.update(path=str(path), dtype="bfloat16", transformers=TRANSFORMERS, patch=attach(model))
    atomic(a.output, meta)
    print(json.dumps(meta, ensure_ascii=True))


if __name__ == "__main__":
    main()
