"""Replay my ratings to compare ways of choosing what to rate next (docs/design.md).

Every strategy starts from the same 2 random ratings per rated system, then reveals
more of my 350 real ratings, one batch at a time. After each batch I refit the model
and predict my mean rating on each system's 50 items, which I know.

matplotlib is imported inside the plotting functions, so the worker processes don't
each load it (my laptop runs out of memory)."""

from __future__ import annotations

import dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from evalmeasure.active import greedy, linearise, predict_means
from evalmeasure.data import RATED_SYSTEMS, load, rating_to_100
from evalmeasure.model import Content, ModelData, Posterior, fit, prepare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "design.md"
FIGURES = ROOT / "figures"

CHAINS, WARMUP, DRAWS, Q_EVERY = 2, 400, 400, 4
START = 2  # random ratings per system to begin with
BATCH = 14
STEPS = 7  # fits at 14, 28, ..., 98 ratings
REPLICATES = 4
WORKERS = 4

# (strategy, model). The model is fitted after each batch and, for "active", also
# chooses the next batch.
ARMS: tuple[tuple[str, Content], ...] = (
    ("uniform", "gp"),
    ("balanced", "gp"),
    ("active", "gp"),
    ("balanced", "linked"),
    ("active", "linked"),
)
LABEL = {
    ("uniform", "gp"): "uniform, GP",
    ("balanced", "gp"): "balanced, GP",
    ("active", "gp"): "active, GP",
    ("balanced", "linked"): "balanced, with content",
    ("active", "linked"): "active, with content",
}

BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8984"
INK, MUTED = "#0b0b0b", "#52514e"
COLOUR = {
    ("uniform", "gp"): YELLOW,
    ("balanced", "gp"): AQUA,
    ("active", "gp"): BLUE,
    ("balanced", "linked"): GREY,
    ("active", "linked"): ORANGE,
}

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]
# per step: (ratings so far, per-system [error, width, covered], ratings per system)
Trace = list[tuple[int, Array, list[int]]]


def style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e4e3df",
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


@dataclasses.dataclass(frozen=True)
class Setup:
    data: ModelData  # with all 350 ratings
    rows: dict[int, NDArray[np.int64]]  # each rated system's 50 rated responses
    truth: dict[int, float]  # my mean rating (0-100) over those 50

    @classmethod
    def build(cls) -> Setup:
        data = prepare(load())
        rows = {}
        for s in RATED_SYSTEMS:
            j = data.systems.index(s)
            rows[j] = np.flatnonzero((data.system_idx == j) & data.rated)
        truth = {
            j: float(rating_to_100(data.y[r].astype(np.float64)).mean()) for j, r in rows.items()
        }
        return cls(data, rows, truth)

    def target(self) -> Array:
        """The systems the design cares about: the rated ones, where I can check it."""
        out = np.zeros(len(self.data.systems))
        out[list(self.rows)] = 1.0
        return out

    def pool(self) -> Mask:
        out = np.zeros(self.data.n, dtype=bool)
        for r in self.rows.values():
            out[r] = True
        return out


def first_ratings(setup: Setup, rng: np.random.Generator) -> Mask:
    revealed = np.zeros(setup.data.n, dtype=bool)
    for r in setup.rows.values():
        revealed[rng.choice(r, START, replace=False)] = True
    return revealed


def random_order(
    setup: Setup, revealed: Mask, balanced: bool, rng: np.random.Generator
) -> list[int]:
    """The order a non-adaptive strategy reveals the rest of my ratings in. 'balanced'
    goes round the systems, so each has the same number of ratings after every batch."""
    left = {j: rng.permutation(r[~revealed[r]]).tolist() for j, r in setup.rows.items()}
    if not balanced:
        everything = [i for r in left.values() for i in r]
        return [int(i) for i in rng.permutation(everything)]
    order: list[int] = []
    while any(left.values()):
        for j in rng.permutation(list(left)):
            if left[j]:
                order.append(int(left[j].pop()))
    return order


def fit_revealed(setup: Setup, revealed: Mask, content: Content, seed: int) -> Posterior:
    data = dataclasses.replace(setup.data, y=np.where(revealed, setup.data.y, 0))
    return fit(
        data, chains=CHAINS, warmup=WARMUP, draws=DRAWS, seed=seed, content=content, q_every=Q_EVERY
    )


def summarise(setup: Setup, post: Posterior, revealed: Mask, rng: np.random.Generator) -> Array:
    """Per rated system: error of the predicted 50-item mean, 95% width, covered or not."""
    draws = predict_means(post, setup.rows, setup.data.y, revealed, rng)
    out = []
    for j, x in draws.items():
        lo, hi = np.quantile(x, [0.025, 0.975])
        out.append([x.mean() - setup.truth[j], hi - lo, float(lo <= setup.truth[j] <= hi)])
    return np.array(out)


def replicate(job: tuple[str, Content, int]) -> Trace:
    strategy, content, rep = job
    setup = Setup.build()
    # every arm gets the same first ratings and the same fit seeds in replicate `rep`
    revealed = first_ratings(setup, np.random.default_rng(1000 + rep))
    order: list[int] = []
    if strategy != "active":
        order = random_order(
            setup, revealed, strategy == "balanced", np.random.default_rng(2000 + rep)
        )
    trace: Trace = []
    for step in range(STEPS):
        post = fit_revealed(setup, revealed, content, seed=10_000 + 100 * rep + step)
        summary = summarise(setup, post, revealed, np.random.default_rng(3000 + 100 * rep + step))
        counts = [int(revealed[r].sum()) for r in setup.rows.values()]
        trace.append((int(revealed.sum()), summary, counts))
        if step == STEPS - 1:
            break
        if strategy == "active":
            pick = greedy(linearise(post), BATCH, setup.pool() & ~revealed, setup.target())
        else:
            pick = order[step * BATCH : (step + 1) * BATCH]
        revealed[pick] = True
    return trace


def tables(traces: dict[tuple[str, Content], list[Trace]], setup: Setup) -> list[str]:
    budgets = [b for b, _, _ in next(iter(traces.values()))[0]]
    head = "| strategy, model | " + " | ".join(str(b) for b in budgets) + " |"
    rule = "|---|" + "---|" * len(budgets)

    def cell(arm: tuple[str, Content], step: int, col: int, kind: str) -> str:
        per_rep = np.array([t[step][1][:, col] for t in traces[arm]])  # (reps, systems)
        if kind == "mae":
            v = np.abs(per_rep).mean(axis=1)
            return f"{v.mean():.1f} ({v.min():.1f}-{v.max():.1f})"
        if kind == "width":
            return f"{per_rep.mean():.1f}"
        return f"{int(per_rep.sum())}/{per_rep.size}"

    lines = [
        "# Which responses to rate: replaying my ratings",
        "",
        "Written by `scripts/run_design.py`; don't edit by hand. Method in",
        "`docs/design.md`.",
        "",
        f"Each run starts from the same {START} random ratings for each of my",
        f"{len(setup.rows)} rated systems ({START * len(setup.rows)} ratings), then reveals "
        f"{BATCH} more of my real ratings at a time:",
        "",
        "- uniform: at random from the ones left;",
        "- balanced: at random, but going round the systems so each has the same number;",
        "- active: the batch that most reduces the model's (linearised) variance of the",
        "  rated systems' scores, chosen from the fit after the previous batch.",
        "",
        f"After each batch the model is refitted ({CHAINS} chains, {WARMUP} + {DRAWS} sweeps)",
        "and predicts my mean rating on each system's 50 items: the revealed ratings as",
        "they are, the others simulated from the posterior. The truth is my actual mean.",
        f"{REPLICATES} replicates, each with its own first ratings and random orders; within a",
        "replicate every strategy shares the first ratings and the fit seeds.",
        "",
        "## Mean absolute error over the 7 systems (0-100)",
        "",
        "Mean over replicates, with the range over replicates in brackets. Columns are the",
        "number of ratings revealed so far.",
        "",
        head,
        rule,
    ]
    for arm in traces:
        cells = [cell(arm, i, 0, "mae") for i in range(len(budgets))]
        lines.append(f"| {LABEL[arm]} | " + " | ".join(cells) + " |")
    lines += ["", "## Mean width of the 95% intervals", "", head, rule]
    for arm in traces:
        cells = [cell(arm, i, 1, "width") for i in range(len(budgets))]
        lines.append(f"| {LABEL[arm]} | " + " | ".join(cells) + " |")
    lines += ["", "## Intervals that contain my mean (systems x replicates)", "", head, rule]
    for arm in traces:
        cells = [cell(arm, i, 2, "cover") for i in range(len(budgets))]
        lines.append(f"| {LABEL[arm]} | " + " | ".join(cells) + " |")

    names = [setup.data.systems[j] for j in setup.rows]
    lines += [
        "",
        f"## Where the active designs put their {budgets[-1]} ratings",
        "",
        "Mean number of ratings per system at the end, over replicates. 'balanced' has",
        f"{budgets[-1] // len(names)} each.",
        "",
        "| strategy, model | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for arm in traces:
        if arm[0] != "active":
            continue
        counts = np.mean([t[-1][2] for t in traces[arm]], axis=0)
        lines.append(f"| {LABEL[arm]} | " + " | ".join(f"{c:.1f}" for c in counts) + " |")
    lines += [
        "",
        "## Error per system at the end",
        "",
        f"Mean absolute error of each system's prediction at {budgets[-1]} ratings, over",
        "replicates.",
        "",
        "| strategy, model | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for arm in traces:
        err = np.mean([np.abs(t[-1][1][:, 0]) for t in traces[arm]], axis=0)
        lines.append(f"| {LABEL[arm]} | " + " | ".join(f"{e:.1f}" for e in err) + " |")
    lines += [
        "",
        "The same errors with their sign (prediction minus my mean), averaged over",
        "replicates. If the errors were noise these would be near 0 and change sign",
        "between strategies.",
        "",
        "| strategy, model | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for arm in traces:
        err = np.mean([t[-1][1][:, 0] for t in traces[arm]], axis=0)
        lines.append(f"| {LABEL[arm]} | " + " | ".join(f"{e:+.1f}" for e in err) + " |")
    return lines + [""]


def figure(traces: dict[tuple[str, Content], list[Trace]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for arm, runs in traces.items():
        budgets = [b for b, _, _ in runs[0]]
        mae = np.array([[np.abs(s[:, 0]).mean() for _, s, _ in t] for t in runs])
        width = np.array([[s[:, 1].mean() for _, s, _ in t] for t in runs])
        style_kw = {"color": COLOUR[arm], "lw": 2, "marker": "o", "ms": 3.5, "label": LABEL[arm]}
        if arm[1] == "linked":
            style_kw["ls"] = "--"
        ax1.plot(budgets, mae.mean(axis=0), **style_kw)  # type: ignore[arg-type]
        ax2.plot(budgets, width.mean(axis=0), **style_kw)  # type: ignore[arg-type]
    ax1.set_ylabel("mean absolute error, 0-100")
    ax2.set_ylabel("mean width of 95% interval, 0-100")
    for ax in (ax1, ax2):
        ax.set_xlabel("ratings revealed")
        ax.set_ylim(bottom=0)
    ax1.set_title("Error of my predicted 50-item means", loc="left", fontsize=9)
    ax2.set_title("How wide the model says it is", loc="left", fontsize=9)
    ax1.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "design_replay.png")
    plt.close(fig)


def main() -> None:
    setup = Setup.build()
    jobs = [(s, c, rep) for s, c in ARMS for rep in range(REPLICATES)]
    # the active runs choose as they go and can't be split up, so they go first
    jobs.sort(key=lambda j: j[0] != "active")
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        out = list(pool.map(replicate, jobs))
    traces: dict[tuple[str, Content], list[Trace]] = {arm: [] for arm in ARMS}
    for (s, c, _), trace in zip(jobs, out, strict=True):
        traces[(s, c)].append(trace)
    figure(traces)
    RESULTS.write_text("\n".join(tables(traces, setup)))
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
