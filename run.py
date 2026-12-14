"""Extraction lab runner. Run from this folder (pip install -r requirements.txt):

    python run.py extract A            # baseline prompt, Sonnet
    python run.py gepa                 # tune the prompt, writes out/gepa/program.json
    python run.py extract B            # tuned prompt, Sonnet
    python run.py extract C            # tuned prompt, each cheap model
    python run.py socratic             # variant D: reasoning questions per grammar point
    python run.py judge                # cross-vendor judge on the review lessons
    python run.py report               # scores per variant, printed
    python run.py export               # out/export: one review file plus page images

Every stage reads the key's spend before and after, and stops at its share of the cap.
DSPy caches every call on disk, so a rerun of a finished stage costs nothing.
"""

from __future__ import annotations

import json
import random
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dspy
from pydantic import BaseModel

from data import HELD_OUT, OUT, REVIEW, TRAIN, Page, langoal, pages
from program import (CHEAP, EXTRACTOR, FINAL_JUDGE, GEPA_JUDGE, REFLECTOR, PageExtractor,
                     REFINED_INSTRUCTIONS, REFINED3_INSTRUCTIONS, SocraticItems, example_of, gepa_metric, judge_page, judge_questions, judge_score, lm,
                     score_page)
from spend import guard, used

RESULTS = OUT / "results"
GEPA_DIR = OUT / "gepa"
SCORED = REVIEW + HELD_OUT
THREADS = 3  # a new OpenRouter account allows few requests per minute


def _dump(x):
    if isinstance(x, BaseModel):
        return x.model_dump()
    if isinstance(x, list):
        return [_dump(i) for i in x]
    return x


def variant_models(v: str) -> list[tuple[str, str]]:
    """(result name, model) pairs for a variant."""
    if v == "C":
        return [(f"C-{m.split('/')[1]}", m) for m in CHEAP]
    return [(v, EXTRACTOR)]


def program_for(v: str) -> PageExtractor:
    prog = PageExtractor()
    if v in ("B", "C"):
        prog.load(str(GEPA_DIR / "program.json"))
    if v in ("A2", "A3"):
        prog.extract.signature = prog.extract.signature.with_instructions(
            REFINED_INSTRUCTIONS if v == "A2" else REFINED3_INSTRUCTIONS)
    return prog


# OpenRouter list prices in USD per token (input, output), read 2026-12-04.
PRICES = {"anthropic/claude-sonnet-5.5": (2e-6, 1e-5),
          "anthropic/claude-haiku-5.5": (1e-7, 5e-7),
          "openai/gpt-6-luna": (1e-7, 5e-7),
          "deepseek/deepseek-v4.1-flash-1017": (2e-8, 2e-7)}
SOCRATIC_USD, SOCRATIC_SLIDES = 0.27, 90  # the socratic stage's key spend, over its slides


def call_cost(m: dspy.LM) -> dict:
    """Cost and tokens of every call on [m], from OpenRouter's usage block. A cache hit
    reports none, which is why extract() runs uncached when a row has no cost yet."""
    cost = tin = tout = 0
    for h in m.history:
        u = h.get("usage") or {}
        cost += h.get("cost") or 0
        tin += u.get("prompt_tokens") or 0
        tout += u.get("completion_tokens") or 0
    return {"cost": round(cost, 6), "tokens_in": tin, "tokens_out": tout,
            "calls": len(m.history)}


def run_page(prog: PageExtractor, model: str, p: Page) -> dict:
    ex = example_of(p)
    m = lm(model, cache=False)
    try:
        with dspy.context(lm=m):
            pred = prog(**ex.inputs())
        words, grammar, error = _dump(pred.words or []), _dump(pred.grammar or []), None
    except Exception as e:  # a format failure is a result to show, not a crash
        words, grammar, error = [], [], f"{type(e).__name__}: {str(e)[:300]}"
    s = score_page(p.gold, words)
    return {**call_cost(m), "key": p.key, "lesson": p.lesson, "deck": p.deck, "page": p.index + 1,
            "png": str(p.png.relative_to(OUT)), "text": p.text, "words": words,
            "grammar": grammar, "error": error, "gold": p.gold,
            "recall": s["recall"], "gloss": s["gloss"],
            "missed": [g["kana"] for g in s["missed"]],
            "mismatch": [{"kana": g["kana"], "ours": x, "langoal": g["gloss"]}
                         for g, x in s["mismatch"]]}


def extract(v: str, lessons: list[int], cap: float) -> None:
    start = used()
    for name, model in variant_models(v):
        prog = program_for(v)
        for L in lessons:
            path = RESULTS / name / f"L{L:02d}.json"
            ps = pages(L)
            old = {}
            if path.exists():
                old = {r["key"]: r for r in json.loads(path.read_text(encoding="utf-8"))["pages"]
                       if not r["error"] and "cost" in r}
                if len(old) == len(ps):
                    continue
            todo = [p for p in ps if p.key not in old]
            with ThreadPoolExecutor(THREADS) as pool:
                fresh = {r["key"]: r for r in pool.map(lambda p: run_page(prog, model, p), todo)}
            rows = [old.get(p.key) or fresh[p.key] for p in ps]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"variant": name, "model": model, "lesson": L,
                                        "pages": rows}, ensure_ascii=False, indent=1),
                            encoding="utf-8")
            print(f"{name} L{L}: {len(rows)} pages, errors {sum(1 for r in rows if r['error'])}")
            guard(f"extract {name}", cap, start)
    print(f"extract {v}: spent ${used() - start:.2f}")


def gepa(cap: float) -> None:
    start = used()
    # Every slide of the training lessons can teach GEPA something: the judge checks the
    # slides with no Langoal word too, picture-only slides among them. A sample keeps the
    # budget down: each validation pass runs every val slide.
    exs = [example_of(p) for L in TRAIN for p in pages(L)]
    random.Random(0).shuffle(exs)
    train, val = exs[:40], exs[40:60]
    print(f"GEPA: {len(train)} train pages, {len(val)} val pages")
    dspy.configure(lm=lm(EXTRACTOR))

    # The first run passed each slide image to the rewrite model as a text string (DSPy's
    # default reflective dataset calls str() on it), which cost about $15. The multimodal
    # proposer sends the images as images. The metric also checks spend on every call, so
    # the cap holds during the run, not only after it.
    from dspy.teleprompt.gepa.instruction_proposal import MultiModalInstructionProposer

    def capped_metric(*a, **kw):
        if used() - start > cap:
            raise SystemExit(f"gepa: spend ${used() - start:.2f} reached its cap ${cap:.2f}")
        return gepa_metric(*a, **kw)

    opt = dspy.GEPA(metric=capped_metric, max_metric_calls=200, reflection_minibatch_size=3,
                    reflection_lm=lm(REFLECTOR, temperature=1.0, max_tokens=8000),
                    instruction_proposer=MultiModalInstructionProposer(),
                    num_threads=THREADS, track_stats=True, log_dir=str(GEPA_DIR / "log"), seed=0)
    best = opt.compile(PageExtractor(), trainset=train, valset=val)
    GEPA_DIR.mkdir(parents=True, exist_ok=True)
    best.save(str(GEPA_DIR / "program.json"))
    instr = best.extract.signature.instructions
    (GEPA_DIR / "instructions.txt").write_text(instr, encoding="utf-8")
    r = best.detailed_results
    (GEPA_DIR / "summary.json").write_text(json.dumps({
        "val_scores": r.val_aggregate_scores, "best_idx": r.best_idx,
        "candidates": [c["extract"] if isinstance(c, dict) else str(c) for c in r.candidates],
        "metric_calls": r.total_metric_calls}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"GEPA: val scores {r.val_aggregate_scores}, best {r.best_idx}")
    print(f"GEPA: spent ${used() - start:.2f}")
    (GEPA_DIR / "spend.json").write_text(json.dumps({"usd": round(used() - start, 4)}))
    guard("gepa", cap, start)


def socratic(cap: float) -> None:
    start = used()
    gen = dspy.Predict(SocraticItems)
    for L in REVIEW:
        src = json.loads((RESULTS / "B" / f"L{L:02d}.json").read_text(encoding="utf-8"))
        jobs = [(r, i, g) for r in src["pages"] for i, g in enumerate(r["grammar"])]

        def one(job):
            r, i, g = job
            m = lm(EXTRACTOR, cache=False)
            try:
                with dspy.context(lm=m):
                    q = gen(pattern=g["pattern"], explain=g["explain"], examples=g["examples"])
                return r["key"], i, _dump(q.questions), None, call_cost(m)["cost"]
            except Exception as e:
                return r["key"], i, [], f"{type(e).__name__}: {str(e)[:200]}", call_cost(m)["cost"]

        with ThreadPoolExecutor(THREADS) as pool:
            out = list(pool.map(one, jobs))
        by_key = {}
        for key, i, qs, err, cost in out:
            by_key.setdefault(key, {})[i] = {"questions": qs, "error": err, "cost": cost}
        for r in src["pages"]:
            for i, g in enumerate(r["grammar"]):
                g["socratic"] = by_key.get(r["key"], {}).get(i, {"questions": []})
        src["variant"] = "D"
        path = RESULTS / "D" / f"L{L:02d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(src, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"D L{L}: {len(jobs)} grammar points")
        guard("socratic", cap, start)
    print(f"socratic: spent ${used() - start:.2f}")


def judge(cap: float) -> None:
    """Grade every variant on the review and held-out lessons with FINAL_JUDGE, a judge
    GEPA never tuned toward. D shares B's extraction, so it is not judged again."""
    start = used()
    for vdir in sorted(RESULTS.iterdir()):
        if vdir.name == "D":
            continue
        for L in SCORED:
            path = vdir / f"L{L:02d}.json"
            if not path.exists():
                continue
            src = json.loads(path.read_text(encoding="utf-8"))
            todo = [r for r in src["pages"] if not (r.get("judge") and not r["judge"].get("error"))]
            if not todo:
                continue

            def one(r):
                m = lm(FINAL_JUDGE, cache=False)
                try:
                    j = judge_page(dspy.Image.from_path(str(OUT / r["png"])), r["words"],
                                   r["grammar"], FINAL_JUDGE, m)
                    return j | {"error": None, "cost": call_cost(m)["cost"]}
                except Exception as e:
                    return {"verdicts": [], "missing": [], "error": f"{type(e).__name__}: {str(e)[:200]}"}

            with ThreadPoolExecutor(THREADS) as pool:
                for r, j in zip(todo, pool.map(one, todo)):
                    r["judge"] = j
            path.write_text(json.dumps(src, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"judge {vdir.name} L{L}: errors {sum(1 for r in src['pages'] if r['judge'].get('error'))}")
            guard("judge", cap, start)
    judge_d(cap, start)
    print(f"judge: spent ${used() - start:.2f}")


def judge_d(cap: float, start: float) -> None:
    """D's words and grammar are B's, so D takes B's verdicts. Its questions get their own
    text-only judge, one call per grammar point."""
    for L in REVIEW:
        path = RESULTS / "D" / f"L{L:02d}.json"
        if not path.exists():
            continue
        src = json.loads(path.read_text(encoding="utf-8"))
        b = {r["key"]: r for r in json.loads(
            (RESULTS / "B" / f"L{L:02d}.json").read_text(encoding="utf-8"))["pages"]}
        for r in src["pages"]:
            br = b.get(r["key"])
            if br and br["words"] == r["words"]:
                r["judge"] = br.get("judge")
        jobs = [g for r in src["pages"] for g in r["grammar"]
                if (g.get("socratic") or {}).get("questions")
                and not (g["socratic"].get("judge") or {}).get("verdicts")]

        def one(g):
            m = lm(FINAL_JUDGE, cache=False)
            try:
                return {"verdicts": judge_questions(g["pattern"], g["explain"],
                                                    g["socratic"]["questions"], m), "error": None}
            except Exception as e:
                return {"verdicts": [], "error": f"{type(e).__name__}: {str(e)[:200]}"}

        with ThreadPoolExecutor(THREADS) as pool:
            for g, j in zip(jobs, pool.map(one, jobs)):
                g["socratic"]["judge"] = j
        path.write_text(json.dumps(src, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"judge D questions L{L}: {len(jobs)} grammar points")
        guard("judge", cap, start)


def summarize(src: dict) -> dict:
    rows = src["pages"]
    gold = sum(len(r["gold"]) for r in rows)
    found = sum(len(r["gold"]) - len(r["missed"]) for r in rows)
    mism = sum(len(r["mismatch"]) for r in rows)
    lg_ids = {g["id"] for r in rows for g in r["gold"]}
    v = [x["verdict"] for r in rows for x in (r.get("judge") or {}).get("verdicts", [])]
    judged = [r for r in rows if r.get("judge") and not r["judge"].get("error")]
    # Production cost: the extraction calls, plus D's question calls. The judge is the
    # experiment's own overhead, kept apart.
    # LiteLLM left every per-call cost at 0 through OpenRouter, so a row without one is
    # priced from its tokens at the model's list price. That matched the key's measured
    # spend for A ($1.43) and B ($2.16 against $2.20).
    pin, pout = PRICES[src["model"]]
    cost = sum(r.get("cost") or (r.get("tokens_in") or 0) * pin + (r.get("tokens_out") or 0) * pout
               for r in rows)
    socratic = sum((g.get("socratic") or {}).get("cost") or 0 for r in rows for g in r["grammar"])
    if any(g.get("socratic") for r in rows for g in r["grammar"]):
        # The question calls carry no tokens, so D takes the stage's measured key spend,
        # shared by slide over the three review lessons.
        socratic = socratic or SOCRATIC_USD * len(rows) / SOCRATIC_SLIDES
    cost += socratic
    jscore = (sum(judge_score(r["judge"], len(r["words"]) + len(r["grammar"])) for r in judged)
              / len(judged)) if judged else None
    return {"pages": len(rows), "errors": sum(1 for r in rows if r["error"]),
            "cost": round(cost, 4), "cost_per_slide": round(cost / len(rows), 5),
            "tokens_in": sum(r.get("tokens_in") or 0 for r in rows),
            "tokens_out": sum(r.get("tokens_out") or 0 for r in rows),
            "judge_cost": round(sum((r.get("judge") or {}).get("cost") or 0 for r in rows), 4),
            "judge_score": round(jscore, 3) if jscore is not None else None,
            "judge_missing": sum(len(r["judge"]["missing"]) for r in judged),
            "words": sum(len(r["words"]) for r in rows),
            "grammar": sum(len(r["grammar"]) for r in rows),
            "recall": round(found / gold, 3) if gold else None,
            "gloss_agree": round(1 - mism / found, 3) if found else None,
            "langoal_words_on_pages": len(lg_ids),
            "judge_right": v.count("right"), "judge_wrong": v.count("wrong"),
            "judge_unsure": v.count("unsure"),
            **_question_counts(rows)}


def _question_counts(rows: list) -> dict:
    qv = [x["verdict"] for r in rows for g in r["grammar"]
          for x in ((g.get("socratic") or {}).get("judge") or {}).get("verdicts", [])]
    if not any((g.get("socratic") or {}).get("questions") for r in rows for g in r["grammar"]):
        return {}
    return {"questions": sum(len(g["socratic"].get("questions") or []) for r in rows
                             for g in r["grammar"] if g.get("socratic")),
            "q_right": qv.count("right"), "q_wrong": qv.count("wrong"),
            "q_unsure": qv.count("unsure")}


def report() -> dict:
    table = {}
    for vdir in sorted(RESULTS.iterdir()):
        for path in sorted(vdir.glob("L*.json")):
            src = json.loads(path.read_text(encoding="utf-8"))
            table.setdefault(vdir.name, {})[src["lesson"]] = summarize(src)
    for name, by_l in table.items():
        for split, ls in (("review", REVIEW), ("held-out", HELD_OUT)):
            print(f"{name:32s} {split:8s} " + "  ".join(
                f"L{L}: rec {by_l[L]['recall']} gloss {by_l[L]['gloss_agree']} "
                f"judge {by_l[L]['judge_score']} r/w/u {by_l[L]['judge_right']}/"
                f"{by_l[L]['judge_wrong']}/{by_l[L]['judge_unsure']} miss {by_l[L]['judge_missing']} "
                f"err {by_l[L]['errors']}" for L in ls if L in by_l))
    # Cost per variant over every scored lesson, and what extracting every Minna deck
    # would cost at that rate. GEPA's one-time tuning cost is added to B, C and D.
    slides = corpus_slides()
    gepa_cost = gepa_spend()
    costs = {}
    for name, by_l in table.items():
        n = sum(s["pages"] for s in by_l.values())
        c = sum(s["cost"] for s in by_l.values())
        one_time = gepa_cost if name[0] in "BCD" else 0.0  # A and A2 use no GEPA output
        costs[name] = {"slides": n, "cost": round(c, 4),
                       "cost_per_slide": round(c / n, 5) if n else None,
                       "corpus_slides": slides,
                       "corpus_cost": round(c / n * slides, 2) if n else None,
                       "tuning_cost": round(one_time, 2)}
        print(f"{name:32s} cost ${c:.3f} for {n} slides = ${c / max(n, 1):.4f}/slide; "
              f"all {slides} Minna slides ${c / max(n, 1) * slides:.2f} + tuning ${one_time:.2f}")
    (OUT / "report.json").write_text(json.dumps({"lessons": table, "costs": costs}, indent=1),
                                     encoding="utf-8")
    return {"lessons": table, "costs": costs}


def corpus_slides() -> int:
    import fitz
    from data import SOURCE_DIR
    return sum(fitz.open(f).page_count for f in SOURCE_DIR.glob("_みん日_*.pdf"))


def gepa_spend() -> float:
    f = GEPA_DIR / "spend.json"
    return json.loads(f.read_text())["usd"] if f.exists() else 0.0


def export() -> None:
    """Write out/export/lab.json and the review pages' images, for a side-by-side viewer."""
    dest = OUT / "export"
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "img").mkdir(parents=True)
    rep = report()
    table = rep["lessons"]
    lg = langoal()
    lessons = []
    for L in REVIEW:
        variants = {}
        for vdir in sorted(RESULTS.iterdir()):
            path = vdir / f"L{L:02d}.json"
            if path.exists():
                variants[vdir.name] = json.loads(path.read_text(encoding="utf-8"))
        any_v = next(iter(variants.values()))
        page_rows = []
        for i, r in enumerate(any_v["pages"]):
            img = f"L{L:02d}_{i + 1:03d}.png"  # ASCII names: Flutter asset paths
            shutil.copy(OUT / r["png"], dest / "img" / img)
            page_rows.append({
                "key": r["key"], "deck": r["deck"], "page": r["page"], "image": img,
                "text": r["text"], "langoal": [{"kana": g["kana"], "gloss": g["gloss"]} for g in r["gold"]],
                "variants": {name: {k: src["pages"][i].get(k) for k in
                                    ("words", "grammar", "error", "missed", "mismatch", "judge")}
                             for name, src in variants.items()}})
        lessons.append({"lesson": L, "langoal_count": len(lg.get(L, [])),
                        "scores": {name: table[name][L] for name in variants},
                        "models": {name: src["model"] for name, src in variants.items()},
                        "pages": page_rows})
    gepa_instr = (GEPA_DIR / "instructions.txt")
    lab = {"note": "Extraction lab export.",
           "variants": {"A": "baseline prompt", "A2": "baseline plus judge-miss rules",
                        "A3": "A2 plus picture-only slides",
                        "B": "GEPA-tuned prompt",
                        "C": "GEPA-tuned prompt on a cheaper model",
                        "D": "B plus Socratic practice questions"},
           "instructions": {"A": PageExtractor().extract.signature.instructions,
                            "A2": REFINED_INSTRUCTIONS,
                            "A3": REFINED3_INSTRUCTIONS,
                            "B": gepa_instr.read_text(encoding="utf-8") if gepa_instr.exists() else None},
           "judge": FINAL_JUDGE, "gepa_judge": GEPA_JUDGE, "costs": rep["costs"],
           "held_out": {name: {L: by_l[L] for L in HELD_OUT if L in by_l}
                        for name, by_l in table.items()},
           "lessons": lessons}
    (dest / "lab.json").write_text(json.dumps(lab, ensure_ascii=False), encoding="utf-8")
    print(f"export: {dest}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "extract":
        v = sys.argv[2]
        extract(v, SCORED, cap={"A": 4.0, "A2": 2.0, "A3": 2.5, "B": 4.0, "C": 3.0}[v])
    elif cmd == "gepa":
        gepa(cap=5.0)
    elif cmd == "socratic":
        socratic(cap=1.5)
    elif cmd == "judge":
        judge(cap=9.0)
    elif cmd == "report":
        report()
    elif cmd == "export":
        export()
