"""CPU-only evaluator preflight. No judge requests, weights or generation."""

import json

from metric import metric
from numbered_sequence import numbered_passage
from official import check_python, grade
from paths import ROOT


def main():
    assert check_python("assert sum([1, 2]) == 3")[0]
    assert not check_python("assert False")[0]
    assert not check_python("raise SystemExit(0)")[0]
    assert numbered_passage("2. First item.\n3. Second item.")
    assert metric("2. First item.\n3. Second item.")["fmt"] == 1
    for row in json.loads((ROOT / "sets/ifeval.json").read_text()):
        grade("ifeval", {"text": "A clear English sentence."}, row)
    assert grade("gsm8k", {"text": "#### 42"}, {"id": "control", "answer": "42"})["passed"]
    print("Evaluator checks passed.", flush=True)


if __name__ == "__main__":
    main()
