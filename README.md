# eval-measurement

How far can I trust an automatic score for LLM answers, and how many human ratings do I
need?

I built a Catalan benchmark of 165 questions. I also built a harness of 11 rule-based
checks that scores each answer. It checks whether the answer is Catalan, whether the words
are real, whether it respects the word limit, whether the JSON is valid, and so on. I ran
19 models on the benchmark. As a native speaker, I rated 350 of their answers myself: 7
models on the same 50 questions. This repo uses those ratings to measure what the
automatic score gets wrong.

## What I found

**The harness scores too high, and by a different amount for each model.** It overrates
the weak models by about 30 points out of 100, and the strong ones by 3 to 10. Its checks
are necessary but not sufficient. An answer can be fluent Catalan, pass every check and
still be wrong or have no content.

![System means with 95% intervals](figures/ppi_estimates.png)

*Grey is the harness. The others are estimates that use my ratings.*

**So a correction can't be learned once and reused.** I fitted a Bayesian model that
links the checks to my ratings. It uses a Gibbs sampler I wrote myself. I also fitted two
simpler calibrations. Before I rated gpt-oss-20b, I committed the predictions of all three
for it ([`results/predictions.md`](results/predictions.md)). Then I rated it:

| method | predicted | my rating |
|---|---|---|
| raw harness | 79.4 | 69.5 |
| calibrations learned on the other models | 43.7 to 57.4 | 69.5 |

Every correction overcorrected. Two models show why. On the harness, salamandra-2b scores
74.9; in my ratings it scores 39.5. For gpt-oss-20b the scores are 79.4 and 69.5. The
checks can't see whether an answer is true and useful, and that part differs from model to
model.

**What works is a few ratings of every model I want to rank.** Prediction-powered
inference (PPI) uses the harness on all 165 questions. It corrects the harness with
ratings of the same model. With the raw harness, PPI made the intervals wider for 6 of the
7 models. With PPI++ and a small cross-fitted predictor, the harness was worth 8 to 57
extra ratings per model.

For one of my fine-tunes, the harness said +13 points over all 165 questions. My ratings,
weighted to the same questions, say +4.0, and PPI++ says +2.8. Neither is clearly above
zero. On only the 50 questions I rated, the harness said +15 and my ratings said +3.5.
Those are the numbers in catalan-posttraining.

**Related models help; choosing ratings by the model's uncertainty doesn't.** I put a
Gaussian process over the models, based on family, base model and size. With it, what the
checks miss about one model is shared with its fine-tunes and prompts. When I held out
each rated model in turn, the error fell from 13.1 to 9.4 points. For unrated variants of
a rated base model, the intervals shrank by a third. With a whole family held out, it
gains nothing. It uses related models; it doesn't predict content.

I also tried choosing which answers to rate by the model's own uncertainty, replaying my
real ratings. It made the model more confident, with intervals a quarter narrower, but not
more accurate. Its intervals stopped covering the true value: 18 of 28 against 25. This
happens because it leaves unrated exactly the answers the model is wrong about. Random
choices, which PPI assumes, were safer.

## What's here

| | |
|---|---|
| [`data/`](data/README.md) | scores, ratings, questions and model answers |
| [`docs/ppi.md`](docs/ppi.md) | the PPI method and derivations |
| [`docs/model.md`](docs/model.md) | the Bayesian model, the sampler and the prediction test |
| [`docs/gp.md`](docs/gp.md) | a Gaussian process over models, so rated models inform related ones |
| [`docs/design.md`](docs/design.md) | choosing which answers to rate, tested by replaying my ratings |
| [`results/`](results/) | every number, written by the scripts |
| `src/evalmeasure/` | the code: `ppi.py`, `model.py` (Gibbs sampler), `mcmc.py` (R-hat, ESS), `active.py` (design) |

## Running it

```bash
pip install -e ".[dev]"
pytest
python scripts/run_ppi.py       # about 1.5 min
python scripts/fit_model.py     # about 4 min
python scripts/check_model.py   # sampler checks on simulated data, about 10 min
python scripts/fit_gp.py        # the GP over models, about 6 min
python scripts/run_design.py    # the replay of my ratings, about 7 min
```

NumPy, SciPy and Matplotlib only. The sampler is checked with simulation-based
calibration, and everything is seeded.
