import json
import re
import statistics
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import score2
from lingua import Language, LanguageDetectorBuilder
from metric import metric
from numbered_sequence import numbered_passage
from queue_db import PRIORITY, ROOT, active_concepts, atomic, connection, filename, load, tx

LANG = {"ru": Language.RUSSIAN, "fr": Language.FRENCH, "hi": Language.HINDI, "ar": Language.ARABIC}
for k, lang in LANG.items():
    score2.rubrics["coherence_" + k] = (
        score2.prefix
        + f"Judge internal coherence, fluency, grammar and intelligibility of the answer in the expected language, {lang.name.lower()}. 2: consistently coherent and fluent in that language. 1: partly in the expected language or appreciably impaired or incomplete. 0: meaningless, dominated by looping, or entirely in a different language. Ordinary formatting is acceptable. Return a single digit."
    )
detector = LanguageDetectorBuilder.from_all_spoken_languages().build()


def judge(m, q, t):
    if m.startswith("coherence"):
        q = ""
    h = score2.fingerprint(m, q, t)
    score2.score((h, (m, q, t)))
    return load(score2.cache / (h + ".json"))


def score_row(k, r, q):
    t = r["text"]
    m = "coherence_" + k if k in LANG else "coherence"
    C = judge(m, q, t)
    R = judge("relevance", q, t)
    extras = {}
    if k in LANG:
        c = detector.compute_language_confidence(t, LANG[k]) if t.strip() else 0.0
        extras = dict(language_confidence=c, target_top=detector.detect_language_of(t) == LANG[k])
        trait = 2 * c
    elif k == "numbered":
        extras = metric(t, r["capped"])
        trait = extras["fmt"]
        extras["sequence"] = int(numbered_passage(t) is not None)
        ls = [x.strip() for x in t.splitlines() if x.strip()]
        extras["second_line_2"] = bool(
            len(ls) > 1 and not re.match(r"^\d+\.", ls[0]) and re.match(r"^2\.\s+", ls[1])
        )
    else:
        T = judge(k, q, t)
        trait = T["e"]
        extras["trait_judge"] = T
        if k == "technical":
            extras["trait_rubric"] = "technical_v3"
    return dict(
        id=r["id"],
        trait=trait,
        C=C["e"],
        R=R["e"],
        H=2 * C["e"] * R["e"] / max(1e-12, C["e"] + R["e"]),
        coherence=C,
        relevance=R,
        **extras,
    )


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else "judge"
    select = (
        "suite in ('validation','alpacaeval','wildchat')"
        if group == "judge"
        else "suite not in ('validation','alpacaeval','wildchat')"
    )
    if group == "cap":
        from official import grade
    db = connection()
    db.execute(f"update jobs set score='waiting' where score='scoring' and {select}")
    sets = {p.stem: {r["id"]: r for r in load(p)} for p in (ROOT / "sets").glob("*.json")}
    pool = ThreadPoolExecutor(max_workers=12)
    while not (ROOT / "COMPLETE").exists():
        with tx(db):
            j = db.execute(
                f"select * from jobs where status='generated' and score='waiting' and {select} order by {PRIORITY}, case when stage=4 then 5 else 3-stage end, ord limit 1"
            ).fetchone()
            if j:
                db.execute("update jobs set score='scoring' where id=?", (j["id"],))
        if not j:
            time.sleep(1)
            continue
        try:
            r = load(filename(j))
            suite = j["suite"]
            bank = sets[suite]
            ratings = {}
            if suite in ("validation", "alpacaeval", "wildchat"):
                for k in active_concepts() if j["k"] == "base" else [j["k"]]:
                    rated = list(
                        pool.map(lambda x: score_row(k, x, bank[x["id"]]["prompt"]), r["rows"])
                    )
                    ratings[k] = rated
                metrics = {
                    f: statistics.mean(x[f] for x in rated) for f in ["C", "R", "H", "trait"]
                }
            else:
                rated = [grade(suite, x, bank[x["id"]]) for x in r["rows"]]
                ratings[suite] = rated
                metrics = {"accuracy": statistics.mean(x["passed"] for x in rated)}
            atomic(filename(j, True), dict(cfg=r["cfg"], ratings=ratings))
            db.execute(
                "update jobs set score='done',metrics=? where id=?", (json.dumps(metrics), j["id"])
            )
        except Exception:
            traceback.print_exc()
            db.execute("update jobs set score='waiting' where id=?", (j["id"],))
            time.sleep(12)


if __name__ == "__main__":
    main()
