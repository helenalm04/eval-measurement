# eval-measurement

How far can you trust an automatic score for LLM answers, and how many human ratings
do you actually need?

I built a Catalan benchmark (165 questions) and a harness of 11 rule-based checks that
scores each answer: is it Catalan, are the words real, does it respect the word limit,
is the JSON valid, and so on. I ran 19 models on it and rated 350 of their answers
myself as a native speaker (7 models × the same 50 questions). This repo uses those
ratings to measure what the automatic score gets wrong.

## What I found

**The harness is too generous, and by a different amount for each model.** It
overrates the weak models by about 30 points out of 100 and the strong ones by 3 to
10. Its checks are necessary but not sufficient: an answer can be fluent Catalan,
pass every check and still be wrong or say nothing.

![System means with 95% intervals](figures/ppi_estimates.png)

*Grey is the harness, the others are estimates using my ratings.*

**So a correction can't be learned once and reused.** I fitted a Bayesian model
linking the checks to my ratings, with a Gibbs sampler I wrote myself, plus two
simpler calibrations. Before rating gpt-oss-20b I committed their predictions for it
([`results/predictions.md`](results/predictions.md)). Then I rated it:

| method | predicted | my rating |
|---|---|---|
| raw harness | 79.4 | 69.5 |
| calibrations learned on the other models | 43.7 to 57.4 | 69.5 |

Every correction overcorrected. Two models make the point: salamandra-2b scores 74.9
on the harness and 39.5 with me, gpt-oss-20b scores 79.4 and 69.5. What the checks
can't see (whether the answer is true and useful) differs from model to model.

**What works is a few ratings of every model you want to rank.** Prediction-powered
inference (PPI) uses the harness on all 165 questions and corrects it with ratings of
the same model. With the raw harness it made intervals wider for 6 of the 7 models.
With PPI++ and a small cross-fitted predictor, the harness was worth 8 to 57 extra
ratings per model. For one of my fine-tunes, the harness said +13 points; with my
ratings it's about +3, and not clearly above zero.

## Limitations

- One rater: me. A second Catalan speaker is the obvious next step.
- For gpt-oss-20b I rated with an assistant that checked facts and suggested scores,
  and I changed some. The other six models I rated on my own.
- 50 questions per model, and only two of the seven rated models are strong.
- The harness code isn't public yet. [`data/README.md`](data/README.md) explains how it
  works.

## What's here

| | |
|---|---|
| [`data/`](data/README.md) | scores, ratings, questions and model answers |
| [`docs/ppi.md`](docs/ppi.md) | the PPI method and derivations |
| [`docs/model.md`](docs/model.md) | the Bayesian model, the sampler and the prediction test |
| [`results/`](results/) | every number, written by the scripts |
| `src/evalmeasure/` | the code: `ppi.py`, `model.py` (Gibbs sampler), `mcmc.py` (R-hat, ESS) |

## Running it

```bash
pip install -e ".[dev]"
pytest
python scripts/run_ppi.py       # about 1.5 min
python scripts/fit_model.py     # about 4 min
python scripts/check_model.py   # sampler checks on fake data, about 4 min
```

NumPy, SciPy and Matplotlib only. The sampler is checked with simulation-based
calibration, and everything is seeded.
