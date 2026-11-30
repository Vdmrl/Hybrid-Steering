import contextlib
import json
import sys

import torch
from experiment import Runner
from model_common import DynamicCache, load, pref, state
from paths import ROOT

LANGS = ["ru", "fr", "ar", "hi"]
STYLES = ["numbered", "technical", "theistic", "probabilistic"]
CONCEPTS = STYLES + LANGS


def literal_chunk(mod, q, k, v, g, beta, unit, target, initial, normalize):
    state_now = initial
    outputs = []
    for j in range(q.shape[1]):
        result, state_now = mod.torch_recurrent_gated_delta_rule(
            q[:, j : j + 1],
            k[:, j : j + 1],
            v[:, j : j + 1],
            g=g[:, j : j + 1],
            beta=beta[:, j : j + 1],
            initial_state=state_now,
            output_final_state=True,
            use_qk_l2norm_in_kernel=normalize,
        )
        outputs.append(result)
        gap = target - torch.einsum("hk,bhkv->bhv", unit, state_now.float())
        state_now = state_now + 0.25 * unit[None, :, :, None] * gap[:, :, None, :]
    return torch.cat(outputs, 1), state_now


class Engine(Runner):
    def __init__(self):
        self.t, self.m, self.blocks = load()
        self.norm = json.loads((ROOT / "weights" / "reference.json").read_text())
        self.batched_prefill = True
        self.store = {}
        self.letters = self.t([" " + s for s in "ABCD"], add_special_tokens=False).input_ids
        assert all(len(s) == 1 for s in self.letters)

    def use(self, k):
        if k == "base":
            k = "numbered" if (ROOT / "weights" / "numbered.pt").exists() else "technical"
        self.concept = k
        if k not in self.store:
            d = torch.load(
                ROOT / "weights" / (k + ".pt"), map_location=self.m.device, weights_only=True
            )
            rs = d["residual"].float()
            mat = d["matrix"].float()
            u = d["u"].float()
            v = d["right"].float()
            rs = rs / rs.norm(dim=1, keepdim=True) * self.norm["residual"]
            mat = mat / mat.flatten(1).norm(dim=1)[:, None, None, None] * self.norm["gdn"]
            v = v / v.flatten(1).norm(dim=1)[:, None, None] * self.norm["gdn"]
            self.store[k] = (rs, d["layers"], mat, u, v)
        self.rs, self.layers, self.mat, self.u, self.v = self.store[k]

    def mean_matrix(self) -> torch.Tensor:
        cached = getattr(self, "_mean_matrix", {})
        if self.concept not in cached:
            path = ROOT / "weights" / f"mean_{self.concept}.pt"
            raw = torch.load(path, map_location=self.m.device, weights_only=True)["matrix"].float()
            cached[self.concept] = (
                raw / raw.flatten(1).norm(dim=1)[:, None, None, None] * self.norm["gdn"]
            )
            self._mean_matrix = cached
        return cached[self.concept]

    def full_matrix(self, method: str) -> torch.Tensor:
        return self.mean_matrix() if method == "full_mean" else self.mat

    @contextlib.contextmanager
    def seed(self, method, a):
        mod = sys.modules[self.blocks[self.layers[0]].linear_attn.__class__.__module__]
        orig = mod.torch_chunk_gated_delta_rule
        hits = []

        def apply(q, k, v, *args, **kw):
            n = len(hits)
            hits.append(n)
            assert kw.get("initial_state") is None
            unit = self.u[n]
            target = self.v[n][None] * a
            initial = (
                self.full_matrix(method)[n] * a
                if method in ("full", "full_mean")
                else unit[:, :, None] * target[0, :, None, :]
            )[None].contiguous()
            if method == "clamp":
                return literal_chunk(
                    mod,
                    q,
                    k,
                    v,
                    kw["g"],
                    kw["beta"],
                    unit,
                    target,
                    initial,
                    kw.get("use_qk_l2norm_in_kernel", False),
                )
            return orig(q, k, v, *args, **dict(kw, initial_state=initial))

        mod.torch_chunk_gated_delta_rule = apply
        try:
            yield
            assert len(hits) == len(self.layers), hits
        finally:
            mod.torch_chunk_gated_delta_rule = orig

    def prefill(self, ids, cfg):
        scope, m, layer, a = cfg
        c = DynamicCache(config=self.m.config)
        x = torch.tensor([ids], device=self.m.device)
        targets = {}
        begin = scope == "prompt"
        hys = m in ("rank1", "full", "full_mean", "clamp")
        with self.caa(m, layer, a if begin else 0):
            with self.seed(m, a) if hys and begin and a else contextlib.nullcontext():
                self.step(x[:, :-1], c)
        if hys and a:
            for n, i in enumerate(self.layers):
                st = state(c, i)
                u = self.u[n]
                v = self.v[n] * a
                if not begin:
                    if m == "clamp":
                        targets[i] = torch.einsum("hk,bhkv->bhv", u, st.float()) + v
                    st.add_(
                        (
                            self.full_matrix(m)[n] * a
                            if m in ("full", "full_mean")
                            else u[:, :, None] * v[:, None, :]
                        ).to(st)
                    )
                elif m == "clamp":
                    targets[i] = v.unsqueeze(0)
        with self.caa(m, layer, a):
            lg = self.step(x[:, -1:], c)
        return c, lg, len(ids), targets

    def prefill_many(self, sequences: list[list[int]], cfg):
        scope, method, layer, scale = cfg
        width = max(len(seq) for seq in sequences)
        batch = len(sequences)
        device = self.m.device
        token_ids = torch.full((batch, width), self.t.pad_token_id, dtype=torch.long, device=device)
        mask = torch.zeros((batch, width), dtype=torch.long, device=device)
        positions = torch.zeros((batch, width), dtype=torch.long, device=device)
        lengths = []
        for index, seq in enumerate(sequences):
            length = len(seq)
            lengths.append(length)
            token_ids[index, width - length :] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[index, width - length :] = 1
            positions[index, width - length :] = torch.arange(length, device=device)
        cache = DynamicCache(config=self.m.config)
        prompt_scale = scale if scope == "prompt" else 0
        with self.caa(method, layer, prompt_scale):
            self.step(token_ids[:, :-1], cache, mask[:, :-1], positions[:, :-1])
        length_tensor = torch.tensor(lengths, device=device)
        with self.caa(method, layer, scale):
            logits = self.step(token_ids[:, -1:], cache, mask, (length_tensor - 1)[:, None])
        return cache, logits, lengths

    @torch.inference_mode()
    def batch_full(self, data, cfg, cap, suite):
        def template(r):
            if suite in ("mmlu", "humaneval"):
                return r["prompt"]
            return pref(self.t, r["prompt"])

        all_ids = self.t([template(r) for r in data], add_special_tokens=False).input_ids
        method, layer, scale = cfg[1], cfg[2], cfg[3]
        hys = method in ("rank1", "full", "full_mean", "clamp")
        if (hys and scale) or not self.batched_prefill:
            rec = [self.prefill(ids, cfg) for ids in all_ids]
            cs, logits, lens, ts = zip(*rec)
            lg = torch.cat(logits)
            targets = {i: torch.cat([x[i] for x in ts]) for i in ts[0]}
            cache = self.combine(list(cs), list(lens))
            del rec, cs, ts
        else:
            cache, lg, lens = self.prefill_many(all_ids, cfg)
            targets = {}
        if suite == "mmlu":
            scores = lg[:, [s[0] for s in self.letters]].tolist()
            return [
                dict(id=r["id"], prediction=max(range(4), key=zs.__getitem__), logits=zs)
                for r, zs in zip(data, scores)
            ]
        lengths = torch.tensor(lens, device=self.m.device)
        batch = len(data)
        seq = torch.empty((batch, cap), dtype=torch.long, device=self.m.device)
        L = max(lens)
        mask = torch.ones((batch, L + cap), device=self.m.device, dtype=torch.long)
        mask[:, :L] = torch.arange(L, device=self.m.device)[None, :] >= L - lengths[:, None]
        eos = {self.t.eos_token_id, self.t.convert_tokens_to_ids("<|im_end|>")}
        done = torch.zeros(batch, dtype=torch.bool, device=self.m.device)
        scope, m, layer, a = cfg
        with self.caa(m, layer, a):
            for t in range(cap):
                nxt = lg.argmax(-1)
                seq[:, t] = nxt
                for e in eos:
                    done |= nxt == e
                if t + 1 == cap or t % 8 == 7 and done.all().item():
                    break
                for n, i in enumerate(self.layers) if targets else ():
                    st = state(cache, i)
                    u = self.u[n]
                    gap = targets[i] - torch.einsum("hk,bhkv->bhv", u, st.float())
                    st.add_((0.25 * u[None, :, :, None] * gap[:, :, None, :]).to(st))
                lg = self.step(nxt[:, None], cache, mask[:, : L + t + 1], (lengths + t)[:, None])
        result = []
        for r, ids in zip(data, seq[:, : t + 1].tolist()):
            end = next((n for n, x in enumerate(ids) if x in eos), len(ids))
            result.append(
                dict(
                    id=r["id"],
                    text=self.t.decode(ids[:end], skip_special_tokens=True),
                    tokens=end,
                    capped=end == cap,
                )
            )
        return result
