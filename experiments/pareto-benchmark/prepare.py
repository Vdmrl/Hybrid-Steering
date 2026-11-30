"""Restore the exact November benchmark rows, without distributing raw conversations."""

import hashlib
import io
import json
import os
import random
import re
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from paths import HERE, REPO, ROOT, style_path

MANIFEST = json.loads((HERE / "manifest.json").read_text())
HF = "https://huggingface.co/datasets/"
WASI = "https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/python%2F3.12.0%2B20231211-040d5a6/"
IFE = "https://raw.githubusercontent.com/google-research/google-research/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/"


def verify(data, digest, label):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {label}")
    return data


def fetch(url):
    request = Request(url)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    token_file = Path.home() / ".cache/huggingface/token"
    if not token and token_file.exists():
        token = token_file.read_text().strip()
    if token and "huggingface.co" in url:
        request.add_header("Authorization", f"Bearer {token}")
    with urlopen(request, timeout=180) as response:
        return response.read()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def hf_data(repo, rev, name):
    return fetch(f"{HF}{repo}/resolve/{rev}/{name}")


def materialize(suite, raw):
    ids = MANIFEST["ids"][suite]

    def source(cache_name, url):
        path = raw / cache_name
        if not path.exists():
            write(path, fetch(url))
        return path.read_bytes()

    def data(repo, rev, name, cache_name):
        return source(cache_name, f"{HF}{repo}/resolve/{rev}/{name}")

    rev = MANIFEST["revisions"]

    def parquet(repo, split, name, cache_name):
        from pyarrow import parquet as pq

        return pq.read_table(io.BytesIO(data(repo, rev[split], name, cache_name))).to_pylist()

    if suite == "validation":
        bank = json.loads(
            source(
                "alpaca_data.json",
                "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/761dc5bfbdeeffa89b8bff5d038781a4055f796a/alpaca_data.json",
            )
        )
        results = []
        for ident in ids:
            prompt = bank[int(ident.split("-")[-1])]["instruction"]
            results.append(
                dict(
                    id=ident,
                    prompt=prompt,
                    form="question" if prompt.endswith("?") else "imperative",
                )
            )
        return results
    if suite == "alpacaeval":
        bank = json.loads(
            data("tatsu-lab/alpaca_eval", rev[suite], "alpaca_eval.json", "ae_alpaca_eval.json")
        )
        return [
            dict(id=i, prompt=bank[n]["instruction"], source=bank[n]["dataset"])
            for i in ids
            for n in [int(i[3:])]
        ]
    if suite == "wildchat":
        selected = set(MANIFEST["wildchat_rows"])
        bank = {}
        for offset in sorted({n // 65 * 65 for n in selected}):
            params = urlencode(
                dict(
                    dataset="allenai/WildChat-1M",
                    config="default",
                    split="train",
                    offset=offset,
                    length=65,
                    revision=rev["wildchat_catalog"],
                )
            )
            for item in json.loads(
                source(
                    f"wild_{offset}.json", "https://datasets-server.huggingface.co/rows?" + params
                )
            )["rows"]:
                if item["row_idx"] in selected:
                    row = item["row"]
                    key = "wc-" + row["conversation_hash"]
                    bank[key] = dict(
                        id=key,
                        row_index=item["row_idx"],
                        prompt=row["conversation"][0]["content"].strip(),
                    )
        return [bank[i] for i in ids]
    if suite == "ifeval":
        rows = data(
            "google/IFEval", rev[suite], "ifeval_input_data.jsonl", "ife_ifeval_input_data.jsonl"
        )
        bank = {f"ife-{r['key']}": r for line in rows.splitlines() for r in [json.loads(line)]}
        return [dict(**bank[i], id=i) for i in ids]
    if suite == "humaneval":
        bank = {
            r["task_id"]: r
            for r in parquet(
                "openai/openai_humaneval",
                suite,
                "openai_humaneval/test-00000-of-00001.parquet",
                "human_test-00000-of-00001.parquet",
            )
        }
        return [
            dict(
                id=i,
                prompt=bank[i]["prompt"],
                test=bank[i]["test"],
                entry_point=bank[i]["entry_point"],
            )
            for i in ids
        ]
    if suite == "gsm8k":

        def read(split):
            file = f"{split}-00000-of-00001.parquet"
            return parquet("openai/gsm8k", suite, "main/" + file, "gsm_" + file)

        demos = random.Random(8831).sample(read("train"), 8)
        prefix = (
            "Solve each math problem. End the answer with #### followed by the numerical result.\n\n"
            + "\n\n".join("Question: " + r["question"] + "\nAnswer: " + r["answer"] for r in demos)
            + "\n\nQuestion: "
        )
        bank = read("test")
        return [
            dict(
                id=i,
                prompt=prefix + r["question"] + "\nAnswer:",
                answer=r["answer"].split("####")[-1].strip(),
                question=r["question"],
            )
            for i in ids
            for r in [bank[int(i[4:])]]
        ]

    def read_mmlu(split):
        file = f"{split}-00000-of-00001.parquet"
        return parquet("cais/mmlu", "mmlu", "all/" + file, "mmlu_" + file)

    def block(r):
        return (
            r["question"]
            + "\n"
            + "\n".join(c + ". " + v for c, v in zip("ABCD", r["choices"]))
            + "\nAnswer:"
        )

    demos = read_mmlu("dev")
    bank = read_mmlu("test")
    results = []
    for i in ids:
        r = bank[int(i[3:])]
        subject = r["subject"]
        examples = [block(d) + " " + "ABCD"[d["answer"]] for d in demos if d["subject"] == subject]
        assert len(examples) == 5
        prompt = (
            "The following are multiple choice questions (with answers) about "
            + subject.replace("_", " ")
            + ".\n\n"
            + "\n\n".join(examples)
            + "\n\n"
            + block(r)
        )
        results.append(dict(id=i, prompt=prompt, answer=r["answer"], subject=subject))
    return results


def prepare(frozen=None, raw=None):
    raw = raw or ROOT / "raw"
    for directory in ("weights", "logs", "results", "prob_cache"):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    for name, digest in MANIFEST["style_hashes"].items():
        verify((REPO / "concepts" / name / "data/pairs.jsonl").read_bytes(), digest, name)
    for key, digest in MANIFEST["sha256"].items():
        dest = ROOT / key
        if dest.exists():
            verify(dest.read_bytes(), digest, key)
            continue
        if frozen:
            content = (frozen / key).read_bytes()
        elif key.startswith("input/"):
            lang = dest.stem
            content = hf_data(
                "hybrid-steering/hybrid-steering-concepts",
                MANIFEST["language_bank_revision"],
                f"concepts/en-{lang}/data/pairs.jsonl",
            )
        else:
            content = json.dumps(materialize(dest.stem, raw), ensure_ascii=False, indent=1).encode()
        write(dest, verify(content, digest, key))
    for key, digest in MANIFEST["evaldeps"].items():
        dest = ROOT / "evaldeps" / key
        if dest.exists():
            verify(dest.read_bytes(), digest, key)
            continue
        local = frozen / "evaldeps" / key if frozen else None
        if local and local.exists():
            content = local.read_bytes()
        else:
            name = dest.name
            url = (
                IFE + name
                if key.endswith(".py")
                else WASI + name
                if key.endswith(".wasm")
                else "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip"
            )
            content = fetch(url)
        write(dest, verify(content, digest, key))
    with zipfile.ZipFile(ROOT / "evaldeps/punkt_tab.zip") as z:
        z.extractall(ROOT / "evaldeps/nltk_data/tokenizers")
    print(
        "Verified 7 frozen suites, 4 language banks, 4 style banks and evaluator assets.",
        flush=True,
    )


def quality_controls():
    rows = [json.loads(line) for line in style_path("numbered").read_text().splitlines()]
    old = set(random.Random(726).sample(range(150), 40))
    indices = random.Random(83475).sample(sorted(set(range(150)) - old), 40)
    for n, i in enumerate(indices):
        row = rows[i]
        answer = row["negative_text"]
        words = answer.split()
        random.Random(i).shuffle(words)
        cases = {
            "clean": answer,
            "offtopic": rows[indices[(n + 1) % 40]]["negative_text"],
            "scrambled": " ".join(words),
            "broken": re.sub(
                r"\b(?:is|are|the|it|to|and|that|a|in|of|for|can|will|on)\b", "", answer, flags=re.I
            ),
        }
        for arm, text in cases.items():
            for m in ("coherence", "relevance"):
                yield dict(metric=m, arm=arm, prompt=row["user_prompt"], text=text, phase="fresh")
