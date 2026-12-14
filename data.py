"""Extraction lab, data side: render Minna deck pages and build the Langoal answer key.

Each Minna deck page is rendered to a PNG under out/pages/<lesson>/, and its text layer is
kept beside it. The answer key is the Langoal word list for the same lesson, already cleaned
(LAB_ANSWER_KEY, default answer_key.json). The decks and the key are licensed course material
and are not in this repo: point LAB_DECKS and LAB_ANSWER_KEY at your own copies. Langoal and Minna are different sources for one lesson, so
the key is a reference, not ground truth: a word the deck teaches and Langoal lacks is
"unverified", never wrong.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz

LAB = Path(__file__).resolve().parent
OUT = LAB / "out"
SOURCE_DIR = Path(os.environ.get("LAB_DECKS", LAB / "decks"))
ANSWER_KEY = Path(os.environ.get("LAB_ANSWER_KEY", LAB / "answer_key.json"))

# Lesson -> its Minna deck(s). Only lessons that also have a Langoal sheet.
DECKS: dict[int, list[str]] = {
    3: ["_みん日_第3課.pdf"],
    4: ["_みん日_第4課.pdf", "_みん日_第4課_(1).pdf"],
    5: ["_みん日_第5課.pdf"],
    7: ["_みん日_第7課.pdf"],
    8: ["_みん日_第8課.pdf"],
    9: ["_みん日_第9課.pdf", "_みん日_第9課_(1).pdf"],
    10: ["_みん日_第10課.pdf"],
    11: ["_みん日_第11課.pdf"],
    12: ["_みん日_第12課.pdf"],
    13: ["_みん日_第13課_(1).pdf"],
    14: ["_みん日_第14課.pdf"],
    15: ["_みん日_第15課.pdf", "_みん日_第15課_(1).pdf"],
}
REVIEW = [8, 10, 14]  # the lessons reviewed by hand in the app's lab screen
TRAIN = [3, 4, 5, 7, 11, 12]  # GEPA tunes on these
HELD_OUT = [9, 13, 15]  # scored once at the end, never seen by GEPA

KATA_TO_HIRA = {chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)}


def norm_kana(s: str) -> str:
    """Fold a reading for matching: drop spacing, brackets, 〜 and a trailing です."""
    s = re.sub(r"[（(][^）)]*[）)]", "", s)
    s = re.sub(r"[\s\u3000〜~・、。ー\-]", "", s)
    s = "".join(KATA_TO_HIRA.get(ch, ch) for ch in s)
    return re.sub(r"です$", "", s)


I_TO_U = dict(zip("いきぎしちにびみり", "うくぐすつぬぶむる"))


def forms(kana: str) -> set[str]:
    """A reading plus its dictionary form(s) when it is a ます form, folded by norm_kana.

    Langoal lists verbs in the ます form and the decks mostly print the dictionary form, so
    both sides match on this set. Group 1 and group 2 guesses are both kept: a wrong guess
    only adds a string that matches nothing.
    """
    k = norm_kana(kana)
    out = {k}
    if k.endswith("ます") and len(k) > 2:
        stem = k[:-2]
        if stem.endswith("し"):
            out.add(stem[:-1] + "する")
        if stem == "き" or stem.endswith("てき"):
            out.add(stem[:-1] + "くる")
        out.add(stem + "る")
        if stem[-1] in I_TO_U:
            out.add(stem[:-1] + I_TO_U[stem[-1]])
    return {f for f in out if len(f) >= 2}


@dataclass
class Page:
    lesson: int
    deck: str
    index: int  # 0-based page in its deck
    png: Path
    text: str
    gold: list[dict] = field(default_factory=list)  # Langoal words whose reading is on the page

    @property
    def key(self) -> str:
        return f"L{self.lesson:02d}/{Path(self.deck).stem}/p{self.index + 1:02d}"


def langoal() -> dict[int, list[dict]]:
    d = json.loads(ANSWER_KEY.read_text(encoding="utf-8"))
    return {l["lesson"]: l["items"] for l in d["lessons"]}


def _clean(text: str) -> str:
    return re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text).strip()


def pages(lesson: int, dpi: int = 54) -> list[Page]:
    """Render (once) and return every page of the lesson's decks, with its gold words."""
    words = langoal().get(lesson, [])
    out: list[Page] = []
    for deck in DECKS[lesson]:
        doc = fitz.open(SOURCE_DIR / deck)
        folder = OUT / "pages" / f"L{lesson:02d}" / Path(deck).stem
        folder.mkdir(parents=True, exist_ok=True)
        for i, pg in enumerate(doc):
            png = folder / f"p{i + 1:02d}.png"
            if not png.exists():
                pg.get_pixmap(dpi=dpi).save(png)
            text = _clean(pg.get_text())
            # A word counts as taught on a slide only on a short line of its own, the way
            # the decks print a vocabulary card. A word inside an example sentence (a line
            # with 。 or a long line) is used there, not taught.
            lines = [norm_kana(l) for l in text.splitlines()
                     if "。" not in l and len(norm_kana(l)) <= 10]
            tokens = {norm_kana(t) for l in text.splitlines() if "。" not in l
                      for t in re.split(r"[\s　]+", l)}
            # A two-letter reading (ある, いく) hides inside longer words, so it counts
            # only as a whole token.
            gold = [w for w in words
                    if any((f in tokens) or (len(f) >= 3 and any(f in l for l in lines))
                           for f in forms(w["kana"]))]
            out.append(Page(lesson, deck, i, png, text, gold))
    return out
