"""Extraction lab, model side: the DSPy program, the scorer and the model setup.

One LM call per deck page: a per-page score tells GEPA which page went wrong. The page image is the input that matters, because these
slides often give a word's meaning only as a picture. The text layer goes in beside it as a
hint, and it is empty on many pages.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import dspy
from pydantic import BaseModel, Field

from data import Page, forms, norm_kana

KEY_FILE = Path.home() / ".secrets" / "openrouter.key"

# OpenRouter model ids. The judge and the GEPA reflection model come from other vendors
# than the extractor they grade or tune.
EXTRACTOR = "anthropic/claude-sonnet-5.5"
REFLECTOR = "openai/gpt-6.1-sol"
# GEPA tunes toward its judge, so the final grading uses a different one.
GEPA_JUDGE = "google/gemini-4-hydrogen"
FINAL_JUDGE = "openai/gpt-6.1-sol"
CHEAP = ["anthropic/claude-haiku-5.5", "openai/gpt-6-luna", "deepseek/deepseek-v4.1-flash-1017"]


def lm(model: str, **kw) -> dspy.LM:
    if "OPENROUTER_API_KEY" not in os.environ:
        os.environ["OPENROUTER_API_KEY"] = KEY_FILE.read_text(encoding="utf-8").strip()
    # A new OpenRouter account has a low requests-per-minute limit: retry with backoff.
    return dspy.LM(f"openrouter/{model}", max_tokens=kw.pop("max_tokens", 4000),
                   temperature=kw.pop("temperature", 0.0), num_retries=10, **kw)


# ───────────────────────────── output types ─────────────────────────────

class Word(BaseModel):
    # Mark's rule (2026-12-03): a verb headword is dictionary form, never ます form. The ます
    # form belongs only to polite speech, which a headword is not.
    kana: str = Field(description="the word in hiragana or katakana, no romaji; a verb in "
                                  "dictionary form (たべる, いく, する), never ます form")
    gloss: str = Field(description="short English meaning")
    gloss_from: Literal["text", "picture", "both"] = Field(
        description="where the meaning came from on the page")


class Example(BaseModel):
    jp: str = Field(description="the sentence as the slide writes it, keeping its politeness: "
                                "ます form only where the slide uses polite speech")
    en: str


class GrammarPoint(BaseModel):
    pattern: str = Field(description="the pattern as the slide states it, e.g. Nが すきです")
    explain: str = Field(description="one or two plain English sentences")
    examples: list[Example] = Field(default_factory=list)


class SocraticQuestion(BaseModel):
    kind: Literal["predict", "explain", "find_the_flaw", "apply"]
    question: str = Field(description="in English, may quote Japanese")
    answer: str = Field(description="what a right answer contains")


# ───────────────────────────── signatures ─────────────────────────────

BASELINE_INSTRUCTIONS = """\
You read one slide from a Japanese course deck (Minna no Nihongo) and extract its study \
material. List each vocabulary word the slide teaches with its English meaning, and each \
grammar point it teaches with its examples. Use the picture to find a meaning the text does \
not state. Write each verb in dictionary form (たべる, not たべます): use the ます form only \
inside polite speech, such as a polite example sentence. Skip page furniture such as titles \
and page numbers. Return empty lists for a slide that teaches nothing."""


# A2: the baseline plus rules drawn from the final judge's notes on A's misses, and the
# parts of the GEPA prompt that did not cost recall. GEPA's "drop items known only from a
# picture" rule is left out: it emptied the picture slides and lost lesson 9.
REFINED_INSTRUCTIONS = BASELINE_INSTRUCTIONS + """

Read the whole image: headings, small labels, tables and every example sentence. The text \
layer often misses writing. A heading that states a pattern, such as （Time）にいきます, is \
grammar, not page furniture.

List names, places, brands and loanwords the slide labels or uses as a cue, such as \
たなかさん or ユニクロ.

Some slides show an English cue with a picture, such as "What kind of ...?", "Do you have \
...?" or "May I?". The learner says the cue in Japanese. Give the Japanese form this lesson \
teaches for it as a grammar point, with the cue as its meaning.

Give each word the meaning the slide shows. Do not add other dictionary senses the slide \
does not use.

Explain a grammar point only with what the slide states or its examples show. Add no rule \
from outside the slide.

If an example sentence shows a form such as a negative, a past or a たい form, list that form \
as a grammar point, even when the slide does not name it."""


# A3: A2 plus the picture-only rule. Mark confirmed on 2026-12-04 that the class used
# these slides to make learners say the Japanese.
REFINED3_INSTRUCTIONS = REFINED_INSTRUCTIONS + """

On a slide with only a picture and no text, give the Japanese word or sentence the picture \
cues at this lesson's level, such as いぬ for a dog or やさいが きらいです for a person who \
pushes away vegetables. Mark its meaning as from the picture."""


class ExtractPage(dspy.Signature):
    __doc__ = BASELINE_INSTRUCTIONS

    page_image: dspy.Image = dspy.InputField(desc="the slide")
    page_text: str = dspy.InputField(desc="the slide's text layer; often empty or partial")
    lesson: int = dspy.InputField(desc="the course lesson number (第N課)")
    words: list[Word] = dspy.OutputField()
    grammar: list[GrammarPoint] = dspy.OutputField()


class SocraticItems(dspy.Signature):
    """Write practice questions for one grammar point that make the learner reason, not \
recall: predict what a sentence means or whether it is right, explain why a form is used, \
find the flaw in a plausible but wrong sentence, or apply the pattern to a new case. Keep \
every Japanese sentence inside the lesson's level and write it in hiragana and katakana."""

    pattern: str = dspy.InputField()
    explain: str = dspy.InputField()
    examples: list[Example] = dspy.InputField()
    questions: list[SocraticQuestion] = dspy.OutputField(desc="two or three questions")


class PageExtractor(dspy.Module):
    def __init__(self):
        super().__init__()
        self.extract = dspy.Predict(ExtractPage)

    def forward(self, page_image, page_text, lesson):
        return self.extract(page_image=page_image, page_text=page_text, lesson=lesson)


def example_of(p: Page) -> dspy.Example:
    return dspy.Example(page_image=dspy.Image.from_path(str(p.png)), page_text=p.text or "(none)",
                        lesson=p.lesson, gold=p.gold, key=p.key
                        ).with_inputs("page_image", "page_text", "lesson")


# ───────────────────────────── scoring ─────────────────────────────

STOP = {"a", "an", "the", "to", "be", "is", "of", "(", ")", "something", "someone", "sth"}


def _content(gloss: str) -> set[str]:
    return {t for t in re.split(r"[\s,/;()\[\]]+", gloss.lower()) if t and t not in STOP}


def word_forms(w) -> set[str]:
    d = w if isinstance(w, dict) else w.model_dump()
    return forms(d.get("kana", ""))


def slide_form(kana: str, page_text: str) -> str:
    """The form of a reference word that the slide prints, preferring the dictionary form.
    Falls back to the reference's own spelling when the slide prints none of its forms."""
    flat = norm_kana(page_text or "")
    on_slide = [f for f in forms(kana) if f in flat and not f.endswith("ます")]
    return max(on_slide, key=len) if on_slide else kana


def masu_headwords(words: list) -> list[str]:
    """Headwords written in ます form, against Mark's dictionary-form rule. A set phrase
    with a sentence ending (おなかがすきました。) is an expression, not a headword."""
    d = lambda x: x if isinstance(x, dict) else x.model_dump()
    return [d(w)["kana"] for w in words
            if re.search(r"ま(す|した|せん)$", d(w)["kana"].strip())
            and "。" not in d(w)["kana"]]


def score_page(gold: list[dict], words: list) -> dict:
    """Compare one page's extracted words with the Langoal words on that page.

    recall: share of the page's Langoal words found. gloss: share of found words whose
    meaning shares a content word with Langoal's. A word Langoal lacks is unverified.
    """
    found, gloss_ok, missed, mismatch = [], 0, [], []
    for g in gold:
        gf = forms(g["kana"])
        hit = next((w for w in words if word_forms(w) & gf), None)
        if hit is None:
            missed.append(g)
            continue
        found.append(g)
        hit_gloss = hit["gloss"] if isinstance(hit, dict) else hit.gloss
        # Langoal lists a homograph once per meaning (とめます: stop, and park), so any
        # meaning of the same reading on the page counts.
        same = [x for x in gold if forms(x["kana"]) & gf]
        if any(_content(hit_gloss) & _content(x["gloss"]) for x in same):
            gloss_ok += 1
        else:
            mismatch.append((g, hit_gloss))
    gold_forms = set().union(*(forms(g["kana"]) for g in gold)) if gold else set()
    extra = [w for w in words if not (word_forms(w) & gold_forms)]
    recall = len(found) / len(gold) if gold else None
    gloss = gloss_ok / len(found) if found else None
    return {"recall": recall, "gloss": gloss, "missed": missed, "mismatch": mismatch,
            "extra": extra, "n_words": len(words)}


# ───────────────────────────── the judge ─────────────────────────────

class ItemVerdict(BaseModel):
    item: str
    verdict: Literal["right", "wrong", "unsure"]
    why: str


class JudgePage(dspy.Signature):
    """You check study material that a model extracted from one slide of a Japanese course \
deck. For each extracted word and grammar point, compare it with the slide. Answer right \
when the slide supports it, wrong when the slide contradicts it or the item is not on the \
slide, and unsure when you cannot tell from the slide. Check the meaning, the kana, and that \
each meaning belongs to its own word. A verb headword in dictionary form is right when the \
slide prints its ます form. Some slides show only a picture or an English cue, and the learner \
says it in Japanese. An item that gives fitting Japanese for that cue at this lesson's level \
is right, though the slide does not print it. Answer unsure rather than guess. Then list what the \
slide teaches that the extraction lacks: a vocabulary card or a grammar pattern, not every \
word used inside an example sentence."""

    page_image: dspy.Image = dspy.InputField()
    items: list[str] = dspy.InputField(desc="one line per extracted item; may be empty")
    verdicts: list[ItemVerdict] = dspy.OutputField(desc="one per item, same order")
    missing: list[str] = dspy.OutputField(desc="taught items the list lacks; empty if none")


_judge = dspy.Predict(JudgePage)


def items_of(words: list, grammar: list) -> list[str]:
    d = lambda x: x if isinstance(x, dict) else x.model_dump()
    return ([f"word: {d(w)['kana']} = {d(w)['gloss']}" for w in words]
            + [f"grammar: {d(g)['pattern']}: {d(g)['explain']}" for g in grammar])


def judge_page(image: dspy.Image, words: list, grammar: list, model: str,
               m: dspy.LM | None = None) -> dict:
    """[m], when given, is the LM instance to call, so the caller can read its cost."""
    items = items_of(words, grammar)
    with dspy.context(lm=m or lm(model)):
        j = _judge(page_image=image, items=items or ["(nothing extracted)"])
    return {"verdicts": [v.model_dump() for v in j.verdicts], "missing": list(j.missing or []),
            "judged_by": model}


class JudgeQuestions(dspy.Signature):
    """You check practice questions written for one grammar point of a beginner Japanese \
course. For each question, answer right when its answer is correct, the question tests this \
grammar point, and its Japanese is natural and inside a beginner's level. Answer wrong when \
the answer is incorrect, the question tests something else, the Japanese is unnatural, or a \
"find the flaw" sentence has no real flaw or more than one. A verb headword is written in \
dictionary form, and the ます form is right inside polite speech. Answer unsure rather than \
guess, and say why in one sentence."""

    pattern: str = dspy.InputField()
    explain: str = dspy.InputField()
    questions: list[str] = dspy.InputField(desc="one line per question with its answer")
    verdicts: list[ItemVerdict] = dspy.OutputField(desc="one per question, same order")


_judge_q = dspy.Predict(JudgeQuestions)


def question_lines(questions: list) -> list[str]:
    return [f"{q['kind']}: {q['question']} -> answer: {q['answer']}" for q in questions]


def judge_questions(pattern: str, explain: str, questions: list, m: dspy.LM) -> list[dict]:
    with dspy.context(lm=m):
        j = _judge_q(pattern=pattern, explain=explain, questions=question_lines(questions))
    return [v.model_dump() for v in j.verdicts]


def judge_score(j: dict, n_items: int) -> float:
    right = sum(v["verdict"] == "right" for v in j["verdicts"])
    wrong = sum(v["verdict"] == "wrong" for v in j["verdicts"])
    miss = len(j["missing"])
    if n_items == 0:
        return 1.0 if miss == 0 else 0.0
    precision = right / (right + wrong) if right + wrong else 0.5
    coverage = n_items / (n_items + miss)
    return 0.6 * precision + 0.4 * coverage


def gepa_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    """GEPA metric: Langoal words where the slide has them, plus the GEPA judge on every
    slide. Returns a score in [0, 1] and feedback text the reflection model reads."""
    words, grammar = pred.words or [], pred.grammar or []
    fb, parts = [], []
    s = score_page(gold.gold, words)
    # The reference list prints verbs in ます form. The feedback names each word the way
    # the slide prints it, so GEPA never learns the reference's ます habit.
    shown = lambda g: slide_form(g["kana"], gold.page_text)
    if s["recall"] is not None:
        parts.append((0.4, 0.7 * s["recall"] + 0.3 * (s["gloss"] or 0)))
        if s["missed"]:
            fb.append("Missed vocabulary the slide teaches: "
                      + "; ".join(f"{shown(g)} ({g['gloss']})" for g in s["missed"]))
        if s["mismatch"]:
            fb.append("Meaning disagrees with the reference list: "
                      + "; ".join(f"{shown(g)} you said '{x}', reference '{g['gloss']}'"
                                  for g, x in s["mismatch"]))
    masu = masu_headwords(words)
    if masu:
        fb.append("Verb headwords must be dictionary form, never ます form (ます belongs only "
                  "in polite example sentences). Wrong form: " + "; ".join(masu))
    try:
        j = judge_page(gold.page_image, words, grammar, GEPA_JUDGE)
        parts.append((0.6, judge_score(j, len(words) + len(grammar))))
        bad = [v for v in j["verdicts"] if v["verdict"] == "wrong"]
        if bad:
            fb.append("A checker marked these wrong: "
                      + "; ".join(f"{v['item']} ({v['why']})" for v in bad))
        if j["missing"]:
            fb.append("A checker says the slide also teaches: " + "; ".join(j["missing"]))
    except Exception as e:
        fb.append(f"(checker unavailable: {type(e).__name__})")
    if not parts:
        return dspy.Prediction(score=0.5, feedback="Nothing could check this slide.")
    score = sum(w * x for w, x in parts) / sum(w for w, _ in parts)
    if masu:
        score *= 1 - 0.5 * len(masu) / max(len(words), 1)
    if not fb:
        fb.append("Everything on this slide was found and checked right.")
    return dspy.Prediction(score=score, feedback=" ".join(fb))


__all__ = ["lm", "Word", "GrammarPoint", "Example", "SocraticQuestion", "PageExtractor",
           "SocraticItems", "example_of", "score_page", "gepa_metric", "norm_kana",
           "judge_page", "judge_score", "EXTRACTOR", "REFLECTOR", "GEPA_JUDGE",
           "FINAL_JUDGE", "CHEAP"]
