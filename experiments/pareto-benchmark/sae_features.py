"""Pick one Qwen-Scope feature per layer from saved residual pairs.

``weights/resid_<concept>.pt`` has shape ``[pairs, 2, layers, hidden]`` with the
positive text in column 0. The chosen decoder column is the feature whose mean
activation is largest on the positive side minus the negative side.
"""

import sys

import torch
from queue_db import SAE_LAYERS

SAE_REPO = "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100"
TOP_K = 100


def encode(residual: torch.Tensor, encoder: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    pieces = []
    for start in range(0, residual.shape[0], 256):
        batch = residual[start : start + 256]
        pre = batch @ encoder.T + bias
        values, index = pre.topk(TOP_K, dim=-1)
        acts = torch.zeros_like(pre)
        acts.scatter_(-1, index, values)
        pieces.append(acts)
    return torch.cat(pieces, 0)


def feature_direction(positive: torch.Tensor, negative: torch.Tensor, sae: dict) -> tuple[int, torch.Tensor]:
    encoder = sae["W_enc"].float()
    decoder = sae["W_dec"].float()
    if decoder.shape[0] != positive.shape[-1]:
        decoder = decoder.T
    gap = encode(positive, encoder, sae["b_enc"].float()).mean(0)
    gap = gap - encode(negative, encoder, sae["b_enc"].float()).mean(0)
    feature = int(gap.argmax())
    return feature, decoder[:, feature].cpu()


def build(concept: str, root) -> None:
    from huggingface_hub import hf_hub_download

    source = torch.load(root / "weights" / f"resid_{concept}.pt", map_location="cpu", weights_only=True)
    layers = source.shape[2]
    directions = torch.zeros(layers, source.shape[-1])
    features = torch.full((layers,), -1, dtype=torch.long)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for layer in SAE_LAYERS:
        path = hf_hub_download(SAE_REPO, f"layer{layer}.sae.pt", repo_type="model")
        sae = torch.load(path, map_location=device, weights_only=True)
        feature, column = feature_direction(
            source[:, 0, layer].float().to(device),
            source[:, 1, layer].float().to(device),
            sae,
        )
        directions[layer] = column
        features[layer] = feature
        del sae
        print(concept, "layer", layer, "feature", feature, flush=True)
    destination = root / "weights" / f"sae_{concept}.pt"
    temporary = destination.with_suffix(".tmp")
    torch.save({"directions": directions, "features": features}, temporary)
    temporary.replace(destination)
    print("SAE DONE", concept, flush=True)


def main() -> None:
    from paths import ROOT

    concepts = sys.argv[1:] or ["technical", "ar"]
    for concept in concepts:
        build(concept, ROOT)


if __name__ == "__main__":
    main()
