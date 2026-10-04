"""Run the PPI experiments and write results/ppi.md and the figures. Takes about a minute."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from evalmeasure import ppi
from evalmeasure.data import RATED_SYSTEMS, Responses, load, rating_to_100
from evalmeasure.design import strata

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "ppi.md"
FIGURES = ROOT / "figures"

ALPHA = 10.0  # ridge penalty, fixed in advance (see docs/ppi.md)
FOLDS = 10
PAIRS = [
    ("sft05-all", "base05-zeroshot"),
    ("salamandra-2b", "sala-mixed"),
    ("gpt-oss-120b", "salamandra-2b"),
]

# Plot colours, with grey kept for the naive estimate.
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, MUTED = "#0b0b0b", "#52514e"

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]
Method = Callable[[ppi.Sample], ppi.Estimate]


def fmt(e: ppi.Estimate) -> str:
    """Estimate and 95% interval, as they appear in the tables."""
    lo, hi = e.ci()
    return f"{e.estimate:.1f} [{lo:.1f}, {hi:.1f}]"


def style() -> None:
    """Shared look for all the figures."""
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


class Setup:
    """Data plus the two predictors used everywhere: raw harness and cross-fit ridge."""

    def __init__(self) -> None:
        self.d = load()
        self.y = rating_to_100(self.d.human)
        self.x = ppi.features(self.d)
        self.f_raw = self.d.harness * 100
        self.f_cf = ppi.cross_fit(self.x, self.y, self.d.rated, self.d.item_idx, FOLDS, ALPHA)
        # Target (b) is all 165 items, so its mask is every row.
        self.everything = np.ones(self.d.n, dtype=bool)

    def sample(self, system: str, f: Array, target: str) -> ppi.Sample:
        """Sample for one system. "v1" is target (a) and "v3" is target (b)."""
        if target == "v1":
            return ppi.make_sample(self.d, system, f, self.d.rated, self.d.in_v1, finite=True)
        return ppi.make_sample(self.d, system, f, self.d.rated, self.everything, finite=False)


def within_bucket_corr(y: Array, f: Array, bucket: NDArray[np.str_]) -> float:
    """Correlation after removing each bucket's mean."""
    yc, fc = y.copy(), f.copy()
    for b in np.unique(bucket):
        yc[bucket == b] -= y[bucket == b].mean()
        fc[bucket == b] -= f[bucket == b].mean()
    return float((yc @ fc) / np.sqrt((yc @ yc) * (fc @ fc)))


def predictor_table(s: Setup) -> list[str]:
    """How closely each predictor follows my ratings, per system."""
    lines = [
        "## How well each predictor tracks my ratings",
        "",
        "On the 50 rated items of each system. sd(Y) is what the classical estimate pays;",
        "sd(Y - f) is what plain PPI pays. 'within' is the correlation inside buckets,",
        "which is what the stratified estimators can use. Cross-fit means each prediction",
        "comes from a model that never saw that item's ratings.",
        "",
        "| system | mean Y | sd(Y) | harness: corr / within / sd(Y - f) "
        "| cross-fit: corr / within / sd(Y - f) |",
        "|---|---|---|---|---|",
    ]
    for sys in RATED_SYSTEMS:
        m = s.d.system_mask(sys) & s.d.rated
        y, b = s.y[m], s.d.bucket[m]
        cells = []
        for f in (s.f_raw[m], s.f_cf[m]):
            cells.append(
                f"{np.corrcoef(y, f)[0, 1]:.2f} / {within_bucket_corr(y, f, b):.2f} "
                f"/ {(y - f).std(ddof=1):.1f}"
            )
        lines.append(f"| {sys} | {y.mean():.1f} | {y.std(ddof=1):.1f} | {cells[0]} | {cells[1]} |")
    return lines + [""]


def main_table(s: Setup, target: str) -> tuple[list[str], dict[str, dict[str, ppi.Estimate]]]:
    """Every estimator for every rated system under one target."""
    title = {
        "v1": "## Target (a): the 67 v1 items, design-based with FPC",
        "v3": "## Target (b): items like the 165 v3 items (superpopulation)",
    }[target]
    lines = [
        title,
        "",
        "Estimate and 95% interval, with the interval width under it. "
        "lambda is the PPI++ weight on f.",
        "",
        "| system | classical | naive (harness) | PPI (harness) | PPI++ (harness) "
        "| PPI++ (cross-fit) |",
        "|---|---|---|---|---|---|",
    ]
    out: dict[str, dict[str, ppi.Estimate]] = {}
    for sys in RATED_SYSTEMS:
        raw, cf = s.sample(sys, s.f_raw, target), s.sample(sys, s.f_cf, target)
        e = {
            "classical": ppi.classical(raw),
            "naive": ppi.naive(raw),
            "ppi": ppi.ppi(raw),
            "ppi++": ppi.ppi_plus_plus(raw),
            "cf ppi++": ppi.ppi_plus_plus(cf),
        }
        out[sys] = e
        cells = [
            fmt(e["classical"]) + f"<br>w {e['classical'].width():.1f}",
            fmt(e["naive"]) + f"<br>w {e['naive'].width():.1f}",
            fmt(e["ppi"]) + f"<br>w {e['ppi'].width():.1f}",
            fmt(e["ppi++"]) + f"<br>w {e['ppi++'].width():.1f}, lambda {e['ppi++'].lam:.2f}",
            fmt(e["cf ppi++"])
            + f"<br>w {e['cf ppi++'].width():.1f}, lambda {e['cf ppi++'].lam:.2f}",
        ]
        lines.append(f"| {sys} | " + " | ".join(cells) + " |")
    lines.append("")
    if target == "v3":
        lines += [
            "### What the harness is worth in human ratings",
            "",
            "Extra ratings = n (Var_classical / Var - 1) with n = 50. A negative number means",
            "that estimator is worse than just using the 50 ratings.",
            "",
            "| system | PPI (harness) | PPI++ (harness) | PPI++ (cross-fit) |",
            "|---|---|---|---|",
        ]
        for sys, e in out.items():
            c = e["classical"]
            vals = [ppi.effective_extra_labels(c, e[k], 50) for k in ("ppi", "ppi++", "cf ppi++")]
            lines.append(f"| {sys} | " + " | ".join(f"{v:+.0f}" for v in vals) + " |")
        lines.append("")
    return lines, out


def variance_by_bucket(s: Setup) -> list[str]:
    """Where the classical variance sits, and how well the cross-fit f does there."""
    d = s.d
    buckets = sorted(set(d.bucket.tolist()))
    lines = [
        "### Where the variance is",
        "",
        "Target (b). Each cell: the bucket's share of the classical variance, then the",
        "correlation between my ratings and the cross-fit f inside that bucket.",
        "PPI++ gains most when the buckets carrying the variance are ones where f works.",
        "",
        "| system | " + " | ".join(buckets) + " |",
        "|---|" + "---|" * len(buckets),
    ]
    for sys in RATED_SYSTEMS:
        smp = s.sample(sys, s.f_cf, "v3")
        parts = {}
        for h, w in smp.weights.items():
            y = smp.y[smp.stratum_lab == h]
            f = smp.f_lab[smp.stratum_lab == h]
            ok = y.std() > 0 and f.std() > 0
            parts[h] = (w**2 * y.var(ddof=1) / len(y), np.corrcoef(y, f)[0, 1] if ok else np.nan)
        total = sum(v for v, _ in parts.values())
        cells = [f"{100 * parts[h][0] / total:.0f}% ({parts[h][1]:.2f})" for h in buckets]
        lines.append(f"| {sys} | " + " | ".join(cells) + " |")
    return lines + [""]


def fold_seed_spread(s: Setup) -> list[str]:
    """The cross-fit estimate depends a little on how items are split into folds."""
    est = {sys: [] for sys in RATED_SYSTEMS}  # type: dict[str, list[ppi.Estimate]]
    for seed in range(20):
        f = ppi.cross_fit(s.x, s.y, s.d.rated, s.d.item_idx, FOLDS, ALPHA, seed=seed)
        for sys in RATED_SYSTEMS:
            est[sys].append(ppi.ppi_plus_plus(s.sample(sys, f, "v3")))
    lines = [
        "### Cross-fit: how much the fold split matters",
        "",
        "Target (b), PPI++ with the cross-fit predictor, refitted with 20 different fold seeds.",
        "",
        "| system | estimate range | width range |",
        "|---|---|---|",
    ]
    for sys, es in est.items():
        p = [e.estimate for e in es]
        w = [e.width() for e in es]
        lines.append(f"| {sys} | {min(p):.1f} to {max(p):.1f} | {min(w):.1f} to {max(w):.1f} |")
    return lines + [""]


def exchangeability(s: Setup, rng: np.random.Generator) -> list[str]:
    """Do the items added in v3 get the same harness scores as the v1 items?"""
    d = s.d
    # items x systems matrix of harness scores, items in code order
    h = np.full((len(d.items), len(d.systems)), np.nan)
    h[d.item_idx, d.system_idx] = s.f_raw
    bucket_of = d.item_bucket()
    bucket = np.array([bucket_of[i] for i in d.items])
    # Item-level flags, read off one rated system's rows since every system has
    # the same items.
    first = d.system_mask(RATED_SYSTEMS[0])
    v1 = np.zeros(len(d.items), dtype=bool)
    v1[d.item_idx[first & d.in_v1]] = True
    rated = np.zeros(len(d.items), dtype=bool)
    rated[d.item_idx[first & d.rated]] = True
    new = ~v1
    names, counts = np.unique(bucket, return_counts=True)
    w3 = {str(b): c / len(bucket) for b, c in zip(names, counts, strict=True)}

    # A few empty answers are worth knowing about, since the harness scores them 0.
    empty = np.zeros(len(d.systems))
    ne = d.scores[:, d.scorers.index("non_empty")]
    np.add.at(empty, d.system_idx, ne == 0)
    # One column per system, plus a last column with the mean over all systems.
    values = np.column_stack([h, h.mean(axis=1)])
    stat, p = ppi.stratified_permutation_test(values, new, bucket, w3, 9999, rng)

    lines = [
        "## Exchangeability check: v1 items against the 98 items added in v3",
        "",
        "Statistic: bucket-weighted mean harness score (0-100) on new items minus v1 items.",
        "p-value from 9,999 within-bucket permutations of the new/v1 label. The same",
        "permutations are used for every system, because the item is what gets shuffled.",
        "",
        "| system | empty answers (of 165) | new - v1 | p |",
        "|---|---|---|---|",
    ]
    order = sorted(range(len(d.systems)), key=lambda j: d.systems[j])
    for j in order:
        mark = " (rated)" if d.systems[j] in RATED_SYSTEMS else ""
        lines.append(f"| {d.systems[j]}{mark} | {empty[j]:.0f} | {stat[j]:+.1f} | {p[j]:.3f} |")
    lines.append(f"| mean of all {len(d.systems)} systems | | {stat[-1]:+.1f} | {p[-1]:.3f} |")
    lines.append("")
    small = int((p[:-1] < 0.05).sum())
    lines.append(
        f"{small} of the {len(d.systems)} systems have p < 0.05 "
        "(about 1 expected by chance if nothing differs)."
    )
    lines.append("")

    lines += [
        "Per bucket, using the mean harness per item over all the systems:",
        "",
        "| bucket | v1 items | new items | new - v1 | p |",
        "|---|---|---|---|---|",
    ]
    for b in sorted(w3):
        st, pb = ppi.stratified_permutation_test(values[:, -1], new, bucket, {b: 1.0}, 9999, rng)
        in_b = bucket == b
        lines.append(
            f"| {b} | {(in_b & v1).sum()} | {(in_b & new).sum()} | {st[0]:+.1f} | {pb[0]:.3f} |"
        )
    lines.append("")

    # Sanity check of the design: within v1, rated and unrated items should look alike.
    # Buckets I rated completely have nothing to compare, so I drop them and rescale
    # the weights to sum to 1.
    w1 = {k: float(((bucket == k) & v1).sum()) / v1.sum() for k in w3}
    w1 = {k: v for k, v in w1.items() if ((bucket == k) & v1 & ~rated).any()}
    tot = sum(w1.values())
    w1 = {k: v / tot for k, v in w1.items()}
    st, pr = ppi.stratified_permutation_test(
        values[v1][:, -1], rated[v1], bucket[v1], w1, 9999, rng
    )
    lines += [
        "Design sanity check: inside v1, rated minus unrated items (mean harness over the",
        "systems, only buckets that have unrated items):",
        f"{st[0]:+.1f}, p = {pr[0]:.3f}.",
        "",
    ]
    return lines


def stratified_subsample(
    rng: np.random.Generator,
    item_bucket: NDArray[np.str_],
    items: NDArray[np.int64],
    sizes: dict[str, int],
) -> set[int]:
    """Pick sizes[b] items at random from each bucket b, without replacement."""
    chosen: set[int] = set()
    for b, k in sizes.items():
        pool = items[item_bucket == b]
        chosen.update(rng.choice(pool, k, replace=False).tolist())
    return chosen


def rated_items(d: Responses) -> tuple[NDArray[np.int64], NDArray[np.str_]]:
    """Codes and buckets of the 50 rated items, once each."""
    first = d.system_mask(RATED_SYSTEMS[0]) & d.rated
    return d.item_idx[first], d.bucket[first]


def width_vs_n(s: Setup, rng: np.random.Generator) -> tuple[list[str], dict[str, Array]]:
    """Target (b). Keep a stratified subset of the rated items and pretend the rest are unrated."""
    d = s.d
    items, item_b = rated_items(d)
    full = {st.bucket: st.sampled for st in strata(d)}
    fractions = [0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
    reps = 200
    ns = []
    widths = {
        (sys, m): np.zeros(len(fractions)) for sys in RATED_SYSTEMS for m in ("c", "pp", "cf")
    }
    for i, frac in enumerate(fractions):
        # At least 2 items per bucket, since a variance needs two.
        sizes = {b: max(2, round(frac * k)) for b, k in full.items()}
        ns.append(sum(sizes.values()))
        # Keeping all 50 gives the same items every time, so once is enough.
        n_rep = 1 if frac == 1.0 else reps
        for _ in range(n_rep):
            keep = stratified_subsample(rng, item_b, items, sizes)
            lab = d.rated & np.isin(d.item_idx, list(keep))
            f_cf = ppi.cross_fit(
                s.x, s.y, lab, d.item_idx, FOLDS, ALPHA, seed=int(rng.integers(1 << 31))
            )
            for sys in RATED_SYSTEMS:
                raw = ppi.make_sample(d, sys, s.f_raw, lab, s.everything, finite=False)
                cf = ppi.make_sample(d, sys, f_cf, lab, s.everything, finite=False)
                widths[(sys, "c")][i] += ppi.classical(raw).width() / n_rep
                widths[(sys, "pp")][i] += ppi.ppi_plus_plus(raw).width() / n_rep
                widths[(sys, "cf")][i] += ppi.ppi_plus_plus(cf).width() / n_rep

    lines = [
        "## Interval width against the number of rated items",
        "",
        f"Target (b). Mean 95% width over {reps} stratified subsamples of the 50 rated items",
        "(the cross-fit predictor is refitted on each subsample's labels). Columns are",
        "classical / PPI++ harness / PPI++ cross-fit.",
        "",
        "| items rated | " + " | ".join(RATED_SYSTEMS) + " |",
        "|---|" + "---|" * len(RATED_SYSTEMS),
    ]
    for i, n in enumerate(ns):
        cells = [
            " / ".join(f"{widths[(sys, k)][i]:.1f}" for k in ("c", "pp", "cf"))
            for sys in RATED_SYSTEMS
        ]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines.append("")

    style()
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True)
    for ax in axes.flat[len(RATED_SYSTEMS) :]:
        ax.axis("off")
    for ax, sys in zip(axes.flat[: len(RATED_SYSTEMS)], RATED_SYSTEMS, strict=True):
        for key, colour, label in (
            ("c", BLUE, "classical"),
            ("pp", ORANGE, "PPI++ (harness)"),
            ("cf", AQUA, "PPI++ (cross-fit)"),
        ):
            ax.plot(ns, widths[(sys, key)], color=colour, lw=2, marker="o", ms=4, label=label)
        ax.set_title(sys, fontsize=9, color=INK)
        ax.set_ylim(bottom=0)
    for ax in axes[1]:
        ax.set_xlabel("items rated (of 50)")
    for ax in axes[:, 0]:
        ax.set_ylabel("95% interval width")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Target (b): interval width against number of rated items", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "ppi_width_vs_n.png")
    plt.close(fig)
    return lines, {"n": np.array(ns, dtype=np.float64)}


METHODS = ["classical", "naive", "PPI", "PPI++", "PPI++ cross-fit", "PPI++ in-sample fit"]


def all_methods(
    build: Callable[[Array], ppi.Sample], f_raw: Array, f_cf: Array, f_in: Array
) -> dict[str, ppi.Estimate]:
    """Run every method in METHODS on one sample, built once per predictor."""
    raw = build(f_raw)
    return {
        "classical": ppi.classical(raw),
        "naive": ppi.naive(raw),
        "PPI": ppi.ppi(raw),
        "PPI++": ppi.ppi_plus_plus(raw),
        "PPI++ cross-fit": ppi.ppi_plus_plus(build(f_cf)),
        "PPI++ in-sample fit": ppi.ppi_plus_plus(build(f_in)),
    }


def coverage(s: Setup, rng: np.random.Generator) -> list[str]:
    """Check interval coverage, using my 50 rated items as the truth."""
    r = s.d.subset(s.d.rated)
    y = rating_to_100(r.human)
    x = ppi.features(r)
    f_raw = r.harness * 100
    every = np.ones(r.n, dtype=bool)
    items, item_b = rated_items(s.d)
    buckets = sorted(set(item_b.tolist()))
    reps = 2000

    full = {st.bucket: st.sampled for st in strata(s.d)}
    first = s.d.system_mask(RATED_SYSTEMS[0])
    v3_count = {b: int((first & (s.d.bucket == b)).sum()) for b in buckets}
    w3 = {b: v3_count[b] / int(first.sum()) for b in buckets}
    # row_of[j, item] is the row in r holding system j's answer to that item, so a
    # drawn item can be looked up for all rated systems at once.
    row_of = np.full((len(RATED_SYSTEMS), len(s.d.items)), -1)
    for j, sys in enumerate(RATED_SYSTEMS):
        in_sys = r.system_mask(sys)
        row_of[j, r.item_idx[in_sys]] = np.flatnonzero(in_sys)

    def truth(sys: str, finite: bool) -> float:
        m = r.system_mask(sys)
        if finite:
            return float(y[m].mean())
        return sum(w3[b] * float(y[m & (r.bucket == b)].mean()) for b in buckets)

    def finite_rep(sizes: dict[str, int]) -> list[dict[str, ppi.Estimate]]:
        keep = stratified_subsample(rng, item_b, items, sizes)
        lab = np.isin(r.item_idx, list(keep))
        f_cf = ppi.cross_fit(x, y, lab, r.item_idx, FOLDS, ALPHA, seed=int(rng.integers(1 << 31)))
        f_in = ppi.fit_ridge(x[lab], y[lab], ALPHA).predict(x)
        out = []
        for sys in RATED_SYSTEMS:
            # The default argument pins the current system. Without it every build
            # would see the last one in the loop.
            def build(f: Array, sys: str = sys) -> ppi.Sample:
                return ppi.make_sample(r, sys, f, lab, every, finite=True)

            out.append(all_methods(build, f_raw, f_cf, f_in))
        return out

    def superpop_rep() -> list[dict[str, ppi.Estimate]]:
        lab_items, unl_items = [], []
        for b in buckets:
            pool = items[item_b == b]
            lab_items.append(rng.choice(pool, full[b], replace=True))
            unl_items.append(rng.choice(pool, v3_count[b] - full[b], replace=True))
        li, ui = np.concatenate(lab_items), np.concatenate(unl_items)
        # Rows are stacked system by system, k per system, with the n labelled ones
        # first in each block.
        n, k = len(li), len(li) + len(ui)
        both = np.concatenate([li, ui])
        rows = np.concatenate([row_of[j, both] for j in range(len(RATED_SYSTEMS))])
        lab = np.tile(np.arange(k) < n, len(RATED_SYSTEMS))
        groups = np.tile(both, len(RATED_SYSTEMS))
        xs, ys = x[rows], y[rows]
        f_cf = ppi.cross_fit(xs, ys, lab, groups, FOLDS, ALPHA, seed=int(rng.integers(1 << 31)))
        f_in = ppi.fit_ridge(xs[lab], ys[lab], ALPHA).predict(xs)
        strat = r.bucket[rows]
        out = []
        for j in range(len(RATED_SYSTEMS)):
            sl = slice(j * k, (j + 1) * k)

            # Same trick as above: the default pins this system's slice.
            def build(f: Array, sl: slice = sl) -> ppi.Sample:
                ff, st = f[sl], strat[sl]
                return ppi.Sample(
                    y=ys[sl][:n],
                    f_lab=ff[:n],
                    f_unl=ff[n:],
                    stratum_lab=st[:n],
                    stratum_unl=st[n:],
                    item_lab=np.arange(n),
                    item_unl=np.arange(n, k),
                    weights=w3,
                    finite=False,
                )

            out.append(all_methods(build, f_raw[rows], f_cf, f_in))
        return out

    settings: dict[str, tuple[bool, Callable[[], list[dict[str, ppi.Estimate]]]]] = {
        "finite, 25 of 50 rated": (
            True,
            lambda: finite_rep({b: round(full[b] / 2) for b in buckets}),
        ),
        "finite, 12 of 50 rated": (True, lambda: finite_rep({b: 2 for b in buckets})),
        "superpopulation, 50 rated + 115 unrated": (False, superpop_rep),
    }
    lines = [
        "## Coverage check (semi-synthetic)",
        "",
        "My 50 rated items stand in for the truth, so each system's true mean is known.",
        f"{reps} draws per setting, nominal level 95%. 'finite' settings subsample the 50",
        "without replacement and target their mean (with FPC). The 'superpopulation' setting",
        "draws 50 rated and 115 unrated items with replacement from each bucket's rated",
        "items, the same counts as the real target (b). 'in-sample fit' is the same ridge",
        "as cross-fit but fitted on all of the draw's labels and then used to rectify those",
        "same labels.",
        "",
    ]
    cover: dict[str, Array] = {}
    for name, (finite, rep) in settings.items():
        hit = {m: np.zeros(len(RATED_SYSTEMS)) for m in METHODS}
        wid = {m: np.zeros(len(RATED_SYSTEMS)) for m in METHODS}
        for _ in range(reps):
            for j, (sys, ests) in enumerate(zip(RATED_SYSTEMS, rep(), strict=True)):
                t = truth(sys, finite)
                for m, e in ests.items():
                    lo, hi = e.ci()
                    hit[m][j] += (lo <= t <= hi) / reps
                    wid[m][j] += e.width() / reps
        cover[name] = np.array([hit[m] for m in METHODS])
        lines += [
            f"### {name}",
            "",
            "Coverage (mean width in brackets).",
            "",
            "| method | " + " | ".join(RATED_SYSTEMS) + " |",
            "|---|" + "---|" * len(RATED_SYSTEMS),
        ]
        for m in METHODS:
            cells = [f"{hit[m][j]:.3f} ({wid[m][j]:.1f})" for j in range(len(RATED_SYSTEMS))]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")

    style()
    fig, axes = plt.subplots(1, len(cover), figsize=(10.5, 3.4), sharey=True)
    ypos = np.arange(len(METHODS))[::-1]
    for ax, (name, cov) in zip(axes, cover.items(), strict=True):
        ax.axvline(0.95, color=MUTED, lw=1, ls="--")
        for k in range(len(METHODS)):
            ax.scatter(cov[k], np.full(cov.shape[1], ypos[k]), s=18, color=BLUE, alpha=0.6, lw=0)
            ax.scatter(cov[k].mean(), ypos[k], s=80, marker="|", color=INK, lw=2)
        ax.set_title(name, fontsize=9, color=INK)
        ax.set_xlabel("coverage of nominal 95% interval")
        ax.set_xlim(-0.02, 1.02)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, METHODS)
    fig.suptitle("Coverage (dots: the rated systems, bar: their average)", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "ppi_coverage.png")
    plt.close(fig)
    return lines


def paired_table(s: Setup) -> list[str]:
    """Differences between the pairs in PAIRS, under both targets."""
    lines = [
        "## Paired comparisons (first minus second, same items)",
        "",
        "| pair | target | classical | naive (harness) | PPI++ (harness) | PPI++ (cross-fit) |",
        "|---|---|---|---|---|---|",
    ]
    for a, b in PAIRS:
        for target in ("v1", "v3"):
            raw = ppi.paired(s.sample(a, s.f_raw, target), s.sample(b, s.f_raw, target))
            cf = ppi.paired(s.sample(a, s.f_cf, target), s.sample(b, s.f_cf, target))
            cells = [
                fmt(ppi.classical(raw)),
                fmt(ppi.naive(raw)),
                fmt(ppi.ppi_plus_plus(raw)),
                fmt(ppi.ppi_plus_plus(cf)),
            ]
            tname = "(a) v1" if target == "v1" else "(b) v3"
            lines.append(f"| {a} - {b} | {tname} | " + " | ".join(cells) + " |")
    return lines + [""]


def forest(est: dict[str, dict[str, dict[str, ppi.Estimate]]]) -> None:
    """Plot each system's estimates and intervals, one panel per target."""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    series = (
        ("naive", GREY, "naive (harness)"),
        ("classical", BLUE, "classical"),
        ("ppi++", ORANGE, "PPI++ (harness)"),
        ("cf ppi++", AQUA, "PPI++ (cross-fit)"),
    )
    offsets = np.linspace(-0.27, 0.27, len(series))
    titles = {"v1": "(a) the 67 v1 items", "v3": "(b) items like the 165 v3 items"}
    for ax, (target, by_sys) in zip(axes, est.items(), strict=True):
        for i, sys in enumerate(RATED_SYSTEMS):
            ypos = len(RATED_SYSTEMS) - 1 - i
            for (key, colour, label), off in zip(series, offsets, strict=True):
                e = by_sys[sys][key]
                lo, hi = e.ci()
                ax.plot([lo, hi], [ypos + off] * 2, color=colour, lw=2, solid_capstyle="round")
                ax.scatter(
                    e.estimate,
                    ypos + off,
                    color=colour,
                    s=16,
                    zorder=3,
                    label=label if i == 0 else None,
                )
        ax.set_title(titles[target], fontsize=9, color=INK)
        ax.set_xlabel("mean score, human scale (0-100)")
        ax.set_xlim(0, 100)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(RATED_SYSTEMS)), list(RATED_SYSTEMS)[::-1])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    fig.suptitle("System means with 95% intervals", color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIGURES / "ppi_estimates.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    RESULTS.parent.mkdir(exist_ok=True)
    s = Setup()
    lines = [
        "# PPI results",
        "",
        "Written by `scripts/run_ppi.py`; don't edit by hand. Everything is on the 0-100",
        "human scale (rating 1 = 0, 5 = 100; harness x 100). Methods are in `docs/ppi.md`.",
        f"Cross-fit predictor: ridge (alpha = {ALPHA:g}) on scorer features, {FOLDS} folds",
        f"split by item, fitted on all {len(RATED_SYSTEMS)} rated systems together.",
        "",
    ]
    lines += predictor_table(s)
    est = {}
    for target in ("v1", "v3"):
        block, est[target] = main_table(s, target)
        lines += block
    lines += variance_by_bucket(s)
    lines += fold_seed_spread(s)
    lines += paired_table(s)
    lines += exchangeability(s, np.random.default_rng(1))
    block, _ = width_vs_n(s, np.random.default_rng(2))
    lines += block
    lines += coverage(s, np.random.default_rng(3))
    lines += [
        "## What this can't tell you",
        "",
        "Nothing here says anything about the 12 systems I didn't rate. PPI needs human",
        "ratings of the system being estimated to correct f; without them all that is left",
        "is the naive harness mean and its bias is unknown. That needs a model across",
        "systems.",
        "",
    ]
    forest(est)
    RESULTS.write_text("\n".join(lines))
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
