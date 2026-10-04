"""Predict my mean rating for each unrated system on my 50 items, before I rate any of them.

Writes results/predictions.md. I commit it before rating, so the predictions can't move."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from evalmeasure import ppi
from evalmeasure.data import RATED_SYSTEMS, load, rating_to_100
from evalmeasure.model import Content, Posterior, fit, prepare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "predictions.md"

# Same settings and seeds as the full fits in fit_model.py, so the numbers line up.
CHAINS, WARMUP, DRAWS = 4, 1000, 2000
SEEDS: dict[Content, int] = {"none": 100, "linked": 101}
LABEL = {"none": "one factor", "linked": "with content"}
RIDGE_ALPHA = 10.0

Array = NDArray[np.float64]


def run(content: Content) -> Posterior:
    return fit(
        prepare(load()),
        chains=CHAINS,
        warmup=WARMUP,
        draws=DRAWS,
        seed=SEEDS[content],
        content=content,
    )


def isotonic(x: Array, y: Array) -> tuple[Array, Array]:
    """Increasing fit of y on x by pool-adjacent-violators, at each distinct x."""
    xs, inverse = np.unique(x, return_inverse=True)
    sums = np.bincount(inverse, y)
    counts = np.bincount(inverse).astype(np.float64)
    blocks: list[list[float]] = []
    for s, c in zip(sums, counts, strict=True):
        blocks.append([s, c, 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s2, c2, k2 = blocks.pop()
            blocks[-1][0] += s2
            blocks[-1][1] += c2
            blocks[-1][2] += k2
    fitted = np.concatenate([np.full(int(k), s / c) for s, c, k in blocks])
    return xs, fitted


def main() -> None:
    # The file is a record of what I predicted before rating gpt-oss-20b, so I never
    # overwrite it. Rerunning now would also use the gpt-oss-20b ratings.
    if RESULTS.exists():
        raise SystemExit(f"{RESULTS} already exists and is a record, not overwriting it")
    d = load()
    y = rating_to_100(d.human)
    x = ppi.features(d)
    my_items = np.unique(d.item_idx[d.rated])
    on_my_items = np.isin(d.item_idx, my_items)

    with ProcessPoolExecutor() as pool:
        posts = dict(zip(SEEDS, pool.map(run, SEEDS), strict=True))

    # The baselines are fitted on all 300 ratings, since nothing is held out here.
    xs, fitted = isotonic(d.harness[d.rated], y[d.rated])
    ridge = ppi.fit_ridge(x[d.rated], y[d.rated], RIDGE_ALPHA)

    lines = [
        "# Predictions for the systems I haven't rated",
        "",
        f"Written by `scripts/predict_unrated.py` on {date.today().isoformat()}, before I",
        "rated any of these systems. Each number is a prediction of my mean rating (0-100)",
        "on the same 50 items I rated for the other six systems.",
        "",
        "- harness: the harness mean on those items, x 100;",
        "- isotonic and ridge: the two baselines from the leave-one-system-out test, now",
        "  fitted on all 300 ratings;",
        "- model: 95% predictive interval for the mean of 50 ratings, so it includes my",
        "  rating noise.",
        "",
        "The leave-one-system-out test suggests every method will be too low for a strong",
        "system, because only one of the six systems I rated is strong.",
        "",
        "| system | harness | isotonic | ridge | "
        + " | ".join(f"model, {LABEL[c]}" for c in posts)
        + " |",
        "|---|---|---|---|" + "---|" * len(posts),
    ]
    unrated = [s for s in d.systems if s not in RATED_SYSTEMS]
    harness_of = {s: 100 * d.harness[d.system_mask(s) & on_my_items].mean() for s in unrated}
    for s in sorted(unrated, key=lambda s: -harness_of[s]):
        rows = d.system_mask(s) & on_my_items
        iso = float(np.interp(d.harness[rows], xs, fitted).mean())
        rid = float(ridge.predict(x[rows]).mean())
        cells = [f"{harness_of[s]:.1f}", f"{iso:.1f}", f"{rid:.1f}"]
        for post in posts.values():
            rep = post.draws["rep50"][..., post.data.systems.index(s)].ravel()
            lo, hi = np.quantile(rep, [0.025, 0.975])
            cells.append(f"{rep.mean():.1f} [{lo:.1f}, {hi:.1f}]")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")

    RESULTS.write_text("\n".join(lines) + "\n")
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
