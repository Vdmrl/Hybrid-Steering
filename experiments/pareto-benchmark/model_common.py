import json
import os

import torch
from paths import style_path
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import DynamicCache as DynamicCache

checkpoint = os.environ.get("HYBRID_BENCH_MODEL", "Qwen/Qwen3.5-9B")
revision = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def rows(style):
    return [json.loads(line) for line in style_path(style).read_text().splitlines()]


def load():
    tok = AutoTokenizer.from_pretrained(checkpoint, revision=revision, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(
        checkpoint, revision=revision, dtype=torch.bfloat16, device_map={"": "cuda:0"}
    ).eval()
    layers = m.model.layers if hasattr(m.model, "layers") else m.model.language_model.layers
    return tok, m, layers


def state(c, i):
    s = c.layers[i].recurrent_states
    if isinstance(s, (list, dict, tuple)):
        s = s[0]
    assert s.ndim == 4, s.shape
    return s


def hidden(out):
    return out[0] if isinstance(out, tuple) else out


def pref(tok, q):
    return tok.apply_chat_template(
        [dict(role="user", content=q)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
