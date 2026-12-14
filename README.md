# Slide extraction lab

An experiment that measures how well an AI model turns messy course slides into structured study material, and which prompt does it best.

## Why this exists

### The app it serves

[HabitCrafts](https://github.com/Mark-lichman/HabitCrafts) is a habit app built in Flutter. Its first content track is Japanese study. A learner answers a short review session each day. Each answer is graded and fed to a spaced-repetition scheduler (FSRS, which decides when each item comes back). The app then judges when each item is truly mastered.

All of that runs on **study items**: a word with its meaning, or a grammar pattern with its example sentences. The app is only as good as those items.

### Where the items come from

The source material does not arrive as clean text. It comes from a real Japanese class: slide decks, scanned textbook pages, a tutor's spreadsheet, and pictures of tables. Typing items in by hand is slow, and it is the bottleneck on every new lesson.

So HabitCrafts has an **extraction layer**: a pipeline that turns any source document into reviewed study items. It runs in stages, and each stage hands one typed object to the next:

1. **Ingest** the source file and store it unchanged.
2. **Normalize** it into text, tables or page images, depending on the file's shape.
3. **Classify** the document (a habit lesson, a language lesson, an article) and route it to the matching extractor.
4. **Extract** the items: vocabulary and grammar, for a language lesson.
5. **Validate** with plain code checks, and **evaluate** with a scored test set and an AI judge.
6. **Review**: a person approves or rejects the bundle. Nothing reaches the app without approval.
7. **Publish** the approved items to the app.

### Why accuracy matters more than speed here

A wrong item does real harm. The learner cannot tell it is wrong, so the app drills the mistake into memory, on schedule, for months. A missing item is cheaper: the reviewer notices the gap and adds it.

The review step catches some errors. But a reviewer reading hundreds of items gets tired. The extractor has to be right on its own most of the time, and someone has to know how often it is right. That second need is why this lab exists.

## What the lab tests

This lab tests one stage, **Extract**, on the hardest input the class produces: lesson slides.

The slides are built for a classroom, not for a machine:

- Many have an empty or partial text layer, so the image is the real input.
- Some teach a word with only a picture. The class uses them to prompt the learner to say the Japanese.
- Verbs appear in polite form on the slide, but a study item lists the dictionary form.
- Headings like `（Time）にいきます` look like page titles but teach a grammar pattern.

The lab set out to answer five questions:

1. Can a model extract usable study items from image-first slides?
2. How do you measure accuracy when no perfect answer key exists?
3. Does automatic prompt tuning beat rules written from real mistakes?
4. Can a cheaper model do the job?
5. What does each slide cost?

## The model behind the pipeline

> **Work in progress.** The model changes as real sources run through it. The open questions are listed at the end of this section.

The extraction layer is designed in **OPM** (Object-Process Methodology, ISO 19450). OPM describes a system as **objects** (things that exist, such as a Vocab Item) and **processes** (things that consume objects and yield new ones, such as Mining). Each model has a diagram and matching plain-English sentences. The sentences are the specification.

### The top level

```mermaid
flowchart LR
  A[Source Document] --> B([Ingesting]) --> C([Normalizing]) --> D([Classifying]) --> E([Routing])
  E --> F([Language Lesson Extracting])
  E -.-> G([Habit Lesson Extracting])
  E -.-> H([Article Extracting])
  F --> I[Lesson Bundle: needs review] --> J([Reviewing]) --> K([Publishing]) --> L[Study items in the app]
```

Every arrow between two processes is a queue hop. Two stages share nothing but the object passed between them. So any stage can run on its own worker, be retried from its input, or wait in a queue for hours.

### Inside Language Lesson Extracting

| Stage | Kind | Consumes | Yields |
| --- | --- | --- | --- |
| Segmenting | code | Canonical Text | Sentence Units |
| **Mining** | **AI** | **Sentence Units** | **Vocab Items, Grammar Points** |
| Scoping | AI | Vocab Items, Grammar Points, Curriculum | Lesson Scope |
| Drafting | AI | Lesson Scope, Sentence Units | Lesson Draft |
| Item Generating | AI | Lesson Scope, Grammar Points | Practice Items |
| Validating | code | Practice Items | Validation Result |
| Evaluating | AI | Lesson Draft, Practice Items | Eval Report |
| Assembling | code | everything above | Lesson Bundle |
| Reviewing | person | Lesson Bundle | approved or rejected Bundle |

This lab tests **Mining**.

The first real sources changed the model. Of five sources, only one was prose. The rest were a picture of a table, a vector table, a scanned page and a spreadsheet. The model's single path from file to text lost what mattered in each. The model now splits Normalizing by the source's shape. Slides go further: their meaning lives in the image. So the lab folds Normalizing, Segmenting and Mining into one call that reads the slide image directly.

### From the model to a prompt

Each step below turns part of the model into code:

1. **Each object becomes a typed schema.** Vocab Item becomes a Pydantic model (a typed data class) with fields for the reading, the part of speech and the meaning.
2. **Each process is tagged as code, AI or person.** Only AI processes get a prompt. Validating stays plain code, because a rule a program can check needs no model.
3. **Each AI process becomes a DSPy signature** (a declared set of typed inputs and outputs). The objects it consumes become input fields. The objects it yields become output fields.
4. **Rules go into field descriptions.** For example, the `kana` field says "a verb in dictionary form, never ます form". The rule travels with the field it governs.
5. **The process's purpose becomes the instruction text.** It is the signature's docstring.
6. **DSPy assembles the prompt.** It combines the instruction text, the field names, the field descriptions and the output format into the message the model receives.
7. **The instruction text is then tuned, and the contract stays fixed.** GEPA rewrote it automatically (version B). The judge's notes drove hand edits (A2, A3). The input and output types never changed. That is why every version can be scored on the same test.

A guard test keeps the diagram, the sentences and the stage map in code in step. A stage added to one and missing from another fails the build.

In this lab, the output types are a slide-shaped cut of the model's objects. A slide has no sentence units, so the sentence references are gone. A field records where each meaning came from (text, picture or both), because slides teach some words by picture alone.

### Open questions in the model

- Should a low evaluation score block a bundle, or only flag it for the reviewer?
- At what evaluation score can a bundle skip human review?
- Should vocabulary and grammar points live in their own collections, so the app can answer "which lessons teach this pattern"?
- Japanese is graded by JLPT (N5 to N1), and its mapping to the European CEFR levels is contested. Which level scale does a grammar point carry?

## The core logic

### The extraction contract

One model call per slide. The input is the slide image, its text layer (as a hint only), and the lesson number. The output is typed:

- **Word:** the reading in kana, a short English meaning, and where the meaning came from (text, picture or both).
- **Grammar point:** the pattern as the slide states it, a one or two sentence explanation, and the example sentences with English.

**Why one call per slide:** a score per slide tells you exactly which slide went wrong. A score per lesson only tells you that something did.

**Why "where the meaning came from":** a meaning read from a picture is more likely to be a guess. The reviewer sees which items to check first.

### Two kinds of scoring

No perfect answer key exists for these slides. So the lab scores every output two ways, and each covers the other's blind spot.

**Against a reference list.** A word list for the same lesson, from a different publisher, serves as the reference. The scorer finds which reference words appear on each slide and checks two things:

- **Recall:** did the extraction find each reference word on the slide?
- **Meaning agreement:** does its English meaning share a content word with the reference meaning?

The reference is a different source, so it is not ground truth. A word the slide teaches and the reference lacks counts as "unverified", never as wrong. The scorer also folds verb forms together, so a polite form in the reference matches the dictionary form in the output.

**By an AI judge.** A second model looks at the slide image and the extracted items. It marks each item right, wrong or unsure, and lists anything the slide teaches that the extraction missed. The judge score combines:

- **Precision** (share of items marked right), weighted 0.6.
- **Coverage** (share of taught items found), weighted 0.4.

Precision weighs more because a wrong item does more harm than a missing one, for the reason above.

### Guards against fooling yourself

Each of these exists because the result is worthless without it:

- **The judge is from a different vendor than the extractor.** A model grading its own family's output tends to agree with it.
- **The tuning judge and the final judge differ.** The tuner optimizes toward its judge. A score from that same judge would measure how well the tuner gamed it.
- **Three lessons are held out.** The tuner trains on 6 lessons. 3 more are scored once, at the end, and never seen during tuning.
- **Every stage has a spend cap.** Each stage reads the API key's actual spend before and after, and stops before passing its budget. The first tuning run cost about $15 because a library default sent images as text. The cap exists so that mistake cannot repeat silently.
- **A format failure is a result, not a crash.** It is recorded beside the slide, so a bad prompt shows up as a score, not a stopped run.

## Results

Scores are on the three held-out lessons (134 slides).

| Version | What changed | Judge score | Wrong items | Missed items | Cost per slide |
| --- | --- | --- | --- | --- | --- |
| A | Baseline prompt, Claude Sonnet | 0.89 | 14 | 29 | $0.0064 |
| A2 | A plus rules drawn from the judge's notes on A's misses | 0.95 | 9 | 17 | $0.0076 |
| **A3** | **A2 plus a rule for picture-only slides** | **0.99** | **6** | **7** | **$0.0081** |
| B | Prompt tuned automatically with GEPA | 0.88 | 21 | 27 | $0.0098 |
| C | B's prompt on cheaper models (3 tried) | 0.79 to 0.86 | 29 to 33 | 43 to 52 | $0.0004 to $0.0006 |

Every version found all of the reference words on the held-out slides. The judge is what separates them. Full numbers per lesson are in [results/report.json](results/report.json).

## What the experiment found

- **Reading the judge's notes beat automatic tuning.** GEPA (a prompt optimizer in DSPy) wrote a long, careful prompt, saved in [results/gepa_instructions.txt](results/gepa_instructions.txt). One of its rules was "remove items known only from a picture". That rule emptied the picture slides and dragged one held-out lesson down to 0.77. Rules written by hand from the judge's notes on real misses scored higher and cost less.
- **Picture-only slides needed a rule only a person could supply.** The model could not know the class uses those slides to make learners speak. Once the prompt said so (A3), the misses dropped from 17 to 7.
- **Cheap models are 15 to 25 times cheaper, and clearly worse.** On the same tuned prompt as B, they missed up to twice as many items. For study material the learner trusts, the bigger model pays for itself.
- **The whole course costs about $6 to extract.** At A3's rate, all 718 slides in the course come to about $5.80.

## What happens next

The A3 prompt is the candidate for the **Extract** stage in the HabitCrafts pipeline. Its output enters the pipeline as a bundle marked "needs review". A side-by-side screen in the app shows each slide beside each version's output, so a person can check the items before they are published.

## The code

- **[data.py](data.py):** renders each slide to an image, keeps its text layer, and finds which reference words appear on that slide.
- **[program.py](program.py):** the DSPy extraction program, the typed output schema, the per-slide scorer, and the judge.
- **[run.py](run.py):** runs each stage: extract, tune, judge, report, export.
- **[spend.py](spend.py):** reads the API key's spend and stops a stage at its cap.

## Running it

The course decks and the reference list are licensed material and are not in this repo. To run the lab on your own copies:

```bash
pip install -r requirements.txt
export LAB_DECKS=/path/to/decks              # the PDF decks named in data.py
export LAB_ANSWER_KEY=/path/to/answer_key.json
export OPENROUTER_API_KEY=...                 # or put it in ~/.secrets/openrouter.key
python run.py extract A
python run.py judge
python run.py report
```
