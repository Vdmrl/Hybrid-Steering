import contextlib

import torch
from model_common import hidden
from paths import ROOT
from torch.nn.functional import pad


def clamp_update(hidden_state: torch.Tensor, direction: torch.Tensor, scale: float) -> torch.Tensor:
    """Replace the projection on ``direction`` with ``scale`` times that vector."""
    flat = direction.detach().to(device=hidden_state.device, dtype=torch.float32).reshape(-1)
    unit = flat / flat.norm().clamp_min(1e-8)
    coeff = (hidden_state.float() * unit).sum(dim=-1, keepdim=True)
    updated = hidden_state.float() - coeff * unit + scale * flat
    return updated.to(dtype=hidden_state.dtype)


def pid_controls(
    directions: torch.Tensor, gains: tuple[float, float, float]
) -> torch.Tensor:
    """Layer controls ``Kp r + Ki sum of earlier r + Kd (r - previous r)``.

    The layer before the first one is zero, so its derivative term is ``r`` itself.
    """
    proportional, integral, derivative = gains
    past = torch.zeros_like(directions)
    past[1:] = torch.cumsum(directions, dim=0)[:-1]
    previous = torch.zeros_like(directions)
    previous[1:] = directions[:-1]
    return proportional * directions + integral * past + derivative * (directions - previous)


class Runner:
    def step(self, x, c, mask=None, pos=None):
        return (
            self.m(
                input_ids=x,
                past_key_values=c,
                use_cache=True,
                attention_mask=mask,
                position_ids=pos,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .float()
        )

    def _add_vector(self, layer: int, vector: torch.Tensor):
        vec = vector.detach().to(dtype=torch.bfloat16)

        def hook(module, args, out, vec=vec):
            current = hidden(out)
            edited = current + vec.to(device=current.device, dtype=current.dtype)
            return (edited, *out[1:]) if isinstance(out, tuple) else edited

        return self.blocks[layer].register_forward_hook(hook)

    def _sae_vector(self, layer: int) -> torch.Tensor:
        cached = getattr(self, "_sae_cache", {}).get(self.concept)
        if cached is None:
            path = ROOT / "weights" / f"sae_{self.concept}.pt"
            cached = torch.load(path, map_location=self.m.device, weights_only=True)
            self._sae_cache = getattr(self, "_sae_cache", {})
            self._sae_cache[self.concept] = cached
        vector = cached["directions"][layer].float()
        if vector.norm() == 0:
            raise KeyError(f"SAE direction for {self.concept} layer {layer} is missing")
        return vector / vector.norm().clamp_min(1e-8) * self.norm["residual"]

    @contextlib.contextmanager
    def caa(self, method, layer, a):
        hooks = []
        if a and method == "caa":
            for i in range(len(self.blocks)) if layer == "all" else [layer]:
                hooks.append(self._add_vector(i, self.rs[i] * a))
        elif a and method == "caa_clamp":
            chosen = range(len(self.blocks)) if layer == "all" else [layer]
            for index in chosen:
                direction = self.rs[index].detach().float()

                def hook(module, args, out, direction=direction, scale=a):
                    current = hidden(out)
                    edited = clamp_update(current, direction, scale)
                    return (edited, *out[1:]) if isinstance(out, tuple) else edited

                hooks.append(self.blocks[index].register_forward_hook(hook))
        elif a and method == "pid":
            from queue_db import PID_GAINS

            control = pid_controls(self.rs.float(), PID_GAINS[layer]) * a
            hooks.extend(self._add_vector(i, control[i]) for i in range(len(self.blocks)))
        elif a and method == "sae":
            hooks.append(self._add_vector(layer, self._sae_vector(layer) * a))
        try:
            yield
        finally:
            for hook in hooks:
                hook.remove()

    def combine(self, cs, lens):
        L = max(lens)
        dest = cs[0]
        for i, layer in enumerate(dest.layers):
            if i in self.layers:
                for attr in ["conv_states", "recurrent_states"]:
                    store = getattr(layer, attr)
                    for k in store:
                        store[k] = torch.cat([getattr(c.layers[i], attr)[k] for c in cs], 0)
            else:
                for attr in ["keys", "values"]:
                    combined = torch.cat(
                        [
                            pad(getattr(c.layers[i], attr), (0, 0, L - z, 0))
                            for c, z in zip(cs, lens)
                        ],
                        0,
                    )
                    setattr(layer, attr, combined)
        return dest
