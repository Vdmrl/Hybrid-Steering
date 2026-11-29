import contextlib

import torch
from model_common import hidden
from torch.nn.functional import pad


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

    @contextlib.contextmanager
    def caa(self, method, layer, a):
        hs = []
        if method == "caa" and a:
            for i in range(len(self.blocks)) if layer == "all" else [layer]:
                v = (self.rs[i] * a).to(torch.bfloat16)

                def hook(m, arg, out, vec=v):
                    h = hidden(out) + vec
                    return (h, *out[1:]) if isinstance(out, tuple) else h

                hs.append(self.blocks[i].register_forward_hook(hook))
        try:
            yield
        finally:
            for h in hs:
                h.remove()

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
