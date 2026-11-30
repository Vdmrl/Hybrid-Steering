import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request

from paths import JUDGE, ROOT

model = os.environ.get("HYBRID_BENCH_JUDGE_MODEL") or json.loads(
    (JUDGE / "protocol.json").read_text()
)["model"]
_digit_ids: dict[str, int] | None = None
cache = ROOT / "prob_cache"
rubrics = {p.stem: p.read_text().rstrip("\n") for p in (JUDGE / "prompts").glob("*.txt")}
prefix = rubrics["coherence"].split("\n", 1)[0] + "\n"


def request(path, b):
    url = os.environ["OPENAI_BASE_URL"].rstrip("/").removesuffix("/v1")
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url + path, data=json.dumps(b).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=35) as res:
        return json.load(res)


def load(p):
    return json.loads(p.read_text())


def digit_token_ids() -> dict[str, int]:
    global _digit_ids
    if _digit_ids is not None:
        return _digit_ids
    found: dict[str, int] = {}
    for char in "012":
        body = request(
            "/tokenize",
            {"model": model, "prompt": char, "add_special_tokens": False},
        )
        ids = body["tokens"]
        if len(ids) != 1:
            raise RuntimeError(f"{char!r} tokenized to {ids}, expected one id")
        found[char] = int(ids[0])
    _digit_ids = found
    return found


def fingerprint(m, q, t):
    return hashlib.sha256(
        json.dumps([model, rubrics[m], q if m != "coherence" else "", t]).encode()
    ).hexdigest()


def score(job):
    h, (m, q, t) = job
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / (h + ".json")
    if f.exists():
        return
    data = {"answer": t}
    if m != "coherence":
        data["question"] = q
    messages = [
        dict(role="system", content=rubrics[m]),
        dict(role="user", content=json.dumps(data, ensure_ascii=False)),
    ]
    params = dict(
        model=model,
        messages=messages,
        temperature=1,
        top_p=1,
        max_tokens=1,
        logprobs=True,
        top_logprobs=20,
        chat_template_kwargs=dict(enable_thinking=False, thinking=False),
    )
    for attempt in range(3):
        try:
            result = request("/v1/chat/completions", params)
            arr = result["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            lp = {v["token"]: v["logprob"] for v in arr}
            method = "top20"
            if not all(c in lp for c in "012"):
                digits = digit_token_ids()
                # Request the raw ids of interest explicitly from vLLM; no logits masks.
                more = request(
                    "/v1/chat/completions",
                    dict(params, logprob_token_ids=[digits[c] for c in "012"]),
                )
                arr = more["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                lp.update({v["token"]: v["logprob"] for v in arr})
                method = "top20+ids"
            if not all(c in lp for c in "012"):
                digits = digit_token_ids()
                # Teacher force each digit after the exact tokenized chat prefix. The actual target
                # logprob is always retained in a prompt-logprob trace, even outside its top-k.
                ids = request(
                    "/tokenize",
                    dict(
                        model=model,
                        messages=messages,
                        add_generation_prompt=True,
                        chat_template_kwargs=dict(enable_thinking=False, thinking=False),
                    ),
                )["tokens"]
                missing = [c for c in "012" if c not in lp]
                res = request(
                    "/v1/completions",
                    dict(
                        model=model,
                        prompt=[ids + [digits[c]] for c in missing],
                        temperature=1,
                        max_tokens=1,
                        echo=True,
                        logprobs=1,
                        prompt_logprobs=1,
                    ),
                )
                for c, choice in zip(missing, sorted(res["choices"], key=lambda r: r["index"])):
                    trace = choice.get("prompt_logprobs")
                    token = str(digits[c])
                    if trace:
                        lp[c] = trace[-1][token]["logprob"]
                    else:
                        log = choice["logprobs"]
                        assert log["tokens"][len(ids)] == c
                        lp[c] = log["token_logprobs"][len(ids)]
                method = "teacher-forced"
            values = [lp[c] for c in "012"]
            mass = sum(math.exp(v) for v in values)
            pr = [math.exp(v) / mass for v in values]
            assert all(math.isfinite(v) and v <= 0.0001 for v in values) and 0 < mass < 1.005
            obj = dict(logp=values, p=pr, e=pr[1] + 2 * pr[2], mass=mass, source=method)
            tmp = f.with_suffix("." + str(time.time_ns()) + ".tmp")
            tmp.write_text(json.dumps(obj))
            tmp.replace(f)
            return
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:350]
            if e.code < 500:
                raise RuntimeError((e.code, msg))
            if attempt == 2:
                raise RuntimeError((e.code, msg))
            time.sleep(1 + attempt)
        except (OSError, KeyError, AssertionError, IndexError):
            if attempt == 2:
                raise
            time.sleep(0.5)
