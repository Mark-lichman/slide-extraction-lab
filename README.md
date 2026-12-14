# Slide extraction lab

An experiment that measures how well an AI model pulls structured study material out of messy course slides, and which prompt does it best.

Each slide is one page of a Japanese course deck (Minna no Nihongo). The model returns every vocabulary word with its English meaning, and every grammar point with its example sentences, as typed JSON. The slides are hard to read by machine. Many have an empty or partial text layer. Some give a word's meaning only as a picture.

## Results

Scores are on three held-out lessons (134 slides) that no prompt was tuned on. The judge is a model from a different vendor than the extractor, and a different one from the judge used during tuning.

| Version | What changed | Judge score | Wrong items | Missed items | Cost per slide |
| --- | --- | --- | --- | --- | --- |
| A | Baseline prompt, Claude Sonnet | 0.89 | 14 | 29 | $0.0064 |
| A2 | A plus rules drawn from the judge's notes on A's misses | 0.95 | 9 | 17 | $0.0076 |
| **A3** | **A2 plus a rule for picture-only slides** | **0.99** | **6** | **7** | **$0.0081** |
| B | Prompt tuned automatically with GEPA | 0.88 | 21 | 27 | $0.0098 |
| C | B's prompt on cheaper models (3 tried) | 0.79 to 0.86 | 29 to 33 | 43 to 52 | $0.0004 to $0.0006 |

The judge score weighs precision (share of extracted items the judge marks right) at 0.6 and coverage (share of what the slide teaches that was found) at 0.4. Full numbers per lesson are in [results/report.json](results/report.json).

## What the experiment found

- **Reading the judge's notes beat automatic tuning.** GEPA (a prompt optimizer in DSPy) wrote a long, careful prompt, saved in [results/gepa_instructions.txt](results/gepa_instructions.txt). One of its rules was "remove items known only from a picture". That rule emptied the picture slides and dragged one held-out lesson down to 0.77. Rules written from the judge's notes on real misses scored higher and cost less.
- **Cheap models are 15 to 25 times cheaper, and clearly worse.** On the same tuned prompt as B, they missed up to twice as many items. For this task the bigger model pays for itself.
- **A reference list is not ground truth.** The answer key comes from a different source than the slides. A word the slide teaches and the key lacks is scored "unverified", never wrong. The judge reads the slide itself to catch what the key misses.

## How it works

- **[data.py](data.py):** renders each slide to an image, keeps its text layer, and finds which answer-key words appear on that slide.
- **[program.py](program.py):** the DSPy extraction program, the typed output schema, the per-slide scorer, and the judge. The judge marks each item right, wrong or unsure, and lists what the extraction missed.
- **[run.py](run.py):** runs each stage: extract, tune, judge, report, export.
- **[spend.py](spend.py):** reads the API key's spend before and after each stage, and stops a stage before it passes its budget cap.

Design choices worth noting:

- **One model call per slide**, so a score per slide tells the tuner exactly which slide went wrong.
- **The image is the main input.** The text layer goes in beside it as a hint only.
- **Train, review and held-out lessons are split.** The tuner sees 6 lessons. 3 more are scored once, at the end.
- **Cost is tracked per call**, from token counts at list price, and checked against the API key's measured spend.
- **A format failure is a result, not a crash.** It is recorded and shown beside the slide.

## Running it

The course decks and the answer key are licensed material and are not in this repo. To run the lab on your own copies:

```bash
pip install -r requirements.txt
export LAB_DECKS=/path/to/decks              # the PDF decks named in data.py
export LAB_ANSWER_KEY=/path/to/answer_key.json
export OPENROUTER_API_KEY=...                 # or put it in ~/.secrets/openrouter.key
python run.py extract A
python run.py judge
python run.py report
```
