# Data

Everything here comes from an earlier project of mine: a benchmark for Catalan
instruction-following, and an automatic harness that scores model answers to it. That
code isn't public yet, so this page explains everything you need to read the data.

## The files

| file | what's in it |
|---|---|
| `catalan.csv` | one row per (system, item): every scorer's value, the harness score, my rating |
| `items.jsonl` | the 165 benchmark questions, with references and stated constraints |
| `responses.jsonl` | what each model wrote, plus my notes on 150 of the responses I rated |
| `ratings_gpt-oss-20b.json` | my ratings of gpt-oss-20b, done later: first and final scores, and notes |

19 systems × 165 items = 3,135 rows. `scripts/extract_catalan.py` is how I built them
from the harness's raw output. It's there to show the process; you can't run it without
the harness repo.

## The benchmark

165 questions in Catalan, in six buckets: instruction following (40), translation (35),
factual QA (35), language fidelity (20), summarisation (20) and structured output (15).
Every constraint a question is checked on is stated in the question itself, e.g.
"describe Girona in at most 25 words". All answers were generated at temperature 0.

The first version had 67 items (`in_v1 = 1`). I wrote the other 98 later.

## The harness

Each answer is checked by up to 11 rule-based scorers. Each gives a number from 0 to 1,
or abstains. Not every scorer applies to every item; for example `chrf` only runs on
translation.

| scorer | what it checks |
|---|---|
| `language` | is the answer in Catalan (1) or not (0). Counts words and spellings that only exist in Catalan or only in Spanish, since general language detectors mix the two up |
| `lexical_purity` | share of those language-specific markers that are Catalan. Catches Spanish words inside an answer that is mostly Catalan |
| `lexicon` | share of words found in a Catalan dictionary (hunspell). Catches invented words |
| `agreement` | gender and number agreement inside noun phrases, e.g. `les exercicis físiques`. Abstains if it finds nothing wrong |
| `complete` | was the answer cut off. Abstains if it looks finished |
| `no_loop` | did the answer get stuck repeating itself. Abstains if it finds no loop |
| `constraints` | fraction of the stated constraints met (word limit, sentence count, must / must not contain) |
| `contains_answer` | does the answer contain the reference fact (factual QA) |
| `chrf` | character n-gram overlap with the reference translation |
| `json_valid` | valid JSON with the required keys and allowed values |
| `non_empty` | not empty or degenerate |

The three scorers that abstain when they find nothing work that way on purpose. They
answer "is something specifically broken", not "how good is this", so they only count
when they find a problem.

The harness score of an answer is a weighted mean of the scorers that didn't abstain
(`language` weight 3, `non_empty` 0.5, the rest 2). If any scorer is under 0.5, the
answer's score is capped at that value. I added the cap because without it one invented
word got outvoted by all the scorers that found nothing wrong. `harness_ungated` is the
score without the cap.

The harness also had an LLM judge, but I never switched it on, so its columns are left
out.

## My ratings

I'm a native Catalan speaker. I rated 50 items for 7 systems, 350 ratings, on a 1 to 5
scale. For 150 of them (three systems) I also wrote down what was wrong, and those notes
are in `responses.jsonl`.

My ratings of the first six systems are in the `human` column of `catalan.csv`. I rated
gpt-oss-20b later, after committing predictions for it (`results/predictions.md`), so
its ratings are in `ratings_gpt-oss-20b.json` and `src/evalmeasure/data.py` merges them
in when it loads the data. I rated them with an assistant that checked facts and suggested scores;
I changed some. The file keeps my first scores and my final ones (I changed four on a
second look), plus a note on every answer I gave less than 5. Only the final scores
are used.

### How the 50 items were picked

I didn't choose them. The harness drew them from the 67 v1 items with a fixed seed: up
to 8 at random from each bucket, then 4 more at random from the 21 left over. Running
that code again gives back exactly my 50 items, so I know how the sample was drawn
instead of having to assume it.

Inside a bucket both steps treat every item the same. So once you know how many items a
bucket ended up with, every set of that size was equally likely, and each bucket is a
simple random sample. That is what the stratified estimators in `docs/ppi.md` need.

| bucket | items in v1 | rated |
|---|---|---|
| factual_qa | 12 | 8 |
| instruction_following | 15 | 10 |
| language_fidelity | 12 | 10 |
| structured_output | 8 | 8 (all) |
| summarisation | 6 | 6 (all) |
| translation | 14 | 8 |

This only covers v1. The 98 items I added later didn't exist when the sample was drawn,
so they had no chance of being picked, and saying anything about them needs an
assumption or a model.

## The systems

| system | model | rated by me |
|---|---|---|
| `base05-zeroshot` | Qwen2.5-0.5B-Instruct | yes |
| `sft05-600`, `sft05-long`, `sft05-3ep` | Qwen2.5-0.5B + my LoRA fine-tunes on 600 Catalan examples | |
| `sft05-all` | Qwen2.5-0.5B + my LoRA fine-tune on 4,608 Catalan examples | yes |
| `base-zeroshot` | Qwen2.5-1.5B-Instruct | |
| `base-fewshot` | Qwen2.5-1.5B-Instruct with few-shot examples in the prompt | yes |
| `sft-600` | Qwen2.5-1.5B + my LoRA fine-tune | |
| `qwen3b-base`, `qwen7b-base`, `qwen14b-base` | Qwen2.5 3B, 7B (4-bit) and 14B Instruct | |
| `salamandra-2b` | BSC-LT/salamandra-2b-instruct, pretrained with Catalan | yes |
| `sala-fewshot` | the same with few-shot examples | |
| `sala-mixed`, `sala-constraints` | salamandra-2b + my LoRA fine-tunes | `sala-mixed` |
| `salamandra-7b` | BSC-LT/salamandra-7b-instruct | |
| `gpt-oss-20b`, `gpt-oss-120b` | OpenAI's open-weight models, through an API | both |
| `qwen3.8-27b` | a 27B Qwen model, through an API | |

I also ran Qwen2.5-7B and Llama-3.1-8B through an API, but most of those calls failed
and the answers are error messages, so I left both runs out.

The responses are outputs of the models above, and each model's own licence applies to
them.
