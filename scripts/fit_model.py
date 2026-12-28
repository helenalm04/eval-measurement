from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from evalmeasure import ppi
from evalmeasure.data import RATED_SYSTEMS, Responses, load, rating_to_100
from evalmeasure.mcmc import ess_bulk, ess_tail, rhat
from evalmeasure.model import (
    CEILING,
    FLOOR,
    N_CATEGORIES,
    Content,
    ModelData,
    Posterior,
    fit,
    prepare,
    rating_information,
    scorer_information,
)
from evalmeasure.simulate import harness_score, posterior_truths, scores_matrix, simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "model.md"
FIGURES = ROOT / "figures"

CHAINS = 4
WARMUP = 1000
DRAWS = 2000
LOSO_DRAWS = 1000
MODELS: tuple[Content, ...] = ("none", "linked")
LABEL = {"none": "one factor", "linked": "with content"}
RIDGE_ALPHA = 10.0  # the same ridge as the PPI cross-fit
# Rated systems shown in the information table: the weakest, a middle one, the two strongest.
SHOWN = (0, 3, -2, -1)

BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8984"
INK, MUTED = "#0b0b0b", "#52514e"

Array = NDArray[np.float64]


def style() -> None:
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


def run(job: tuple[Content, tuple[str, ...], int, int]) -> Posterior:
    """One fit. Lives at the top level so the process pool can pickle it."""
    content, hide, seed, draws = job
    data = prepare(load(), hide=hide)
    return fit(data, chains=CHAINS, warmup=WARMUP, draws=draws, seed=seed, content=content)


def interval(x: Array) -> tuple[float, float, float]:
    lo, hi = np.quantile(x, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def fmt(x: Array) -> str:
    m, lo, hi = interval(x)
    return f"{m:.1f} [{lo:.1f}, {hi:.1f}]"


def human_mean(d: Responses, system: str) -> float:
    m = d.system_mask(system) & d.rated
    return float(rating_to_100(d.human[m]).mean())


def isotonic(x: Array, y: Array) -> tuple[Array, Array]:
    """Increasing fit of y on x by pool-adjacent-violators, at each distinct x."""
    xs, inverse = np.unique(x, return_inverse=True)
    sums = np.bincount(inverse, y)
    counts = np.bincount(inverse).astype(np.float64)
    blocks: list[list[float]] = []  # [sum, count, number of x values]
    for s, c in zip(sums, counts, strict=True):
        blocks.append([s, c, 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s2, c2, k2 = blocks.pop()
            blocks[-1][0] += s2
            blocks[-1][1] += c2
            blocks[-1][2] += k2
    fitted = np.concatenate([np.full(int(k), s / c) for s, c, k in blocks])
    return xs, fitted


def predict_isotonic(xs: Array, fitted: Array, x: Array) -> Array:
    out: Array = np.interp(x, xs, fitted)
    return out


def diagnostics(post: Posterior) -> list[str]:
    """Worst R-hat and ESS in each group of parameters."""
    d = post.data
    rated = np.isin(np.arange(len(d.systems)), np.unique(d.system_idx[d.rated]))
    groups: list[tuple[str, Array]] = [
        ("theta (systems)", post.draws["theta"]),
        ("beta (items)", post.draws["beta"]),
        ("cutpoints gamma_2..4", post.draws["cut"][..., 1:]),
        ("a (scorer intercepts)", post.draws["a"]),
        ("lambda (scorer slopes)", post.draws["lam"]),
        ("psi (Tobit noise sd)", post.draws["psi"][..., ~d.binary]),
        (
            "sigma, tau_theta, tau_beta",
            np.stack([post.draws[n] for n in ("sigma", "tau_theta", "tau_beta")], axis=-1),
        ),
        (
            "mu_theta and bucket means",
            np.concatenate([post.draws["mu_theta"][..., None], post.draws["m"]], axis=-1),
        ),
        ("system scores (0-100)", post.draws["score"]),
    ]
    if post.content != "none":
        groups.append(("zeta (rated systems)", post.draws["zeta"][..., rated]))
        groups.append(
            (
                "rho, mu_zeta, tau_zeta",
                np.stack([post.draws[n] for n in ("rho", "mu_zeta", "tau_zeta")], axis=-1),
            )
        )
    if post.content == "gp":
        groups.append(("eps, ell (kernel)", np.stack([post.draws["eps"], post.draws["ell"]], -1)))
        groups.append(("zeta (unrated systems)", post.draws["zeta"][..., ~rated]))
    lines = [
        "| parameters | how many | max R-hat | min bulk ESS | min tail ESS |",
        "|---|---|---|---|---|",
    ]
    for name, x in groups:
        cols = x.reshape(x.shape[0], x.shape[1], -1)
        r = [rhat(cols[..., j]) for j in range(cols.shape[-1])]
        eb = [ess_bulk(cols[..., j]) for j in range(cols.shape[-1])]
        et = [ess_tail(cols[..., j]) for j in range(cols.shape[-1])]
        lines.append(
            f"| {name} | {cols.shape[-1]} | {max(r):.3f} | {min(eb):.0f} | {min(et):.0f} |"
        )
    return lines


def trace_figure(post: Posterior, d: Responses) -> None:
    md = post.data
    scorers = list(md.scorers)
    panels = [
        ("score of gpt-oss-120b", post.draws["score"][..., md.systems.index("gpt-oss-120b")]),
        (
            "score of salamandra-7b (unrated)",
            post.draws["score"][..., md.systems.index("salamandra-7b")],
        ),
        ("lambda, chrf", post.draws["lam"][..., scorers.index("chrf")]),
        ("lambda, language", post.draws["lam"][..., scorers.index("language")]),
        ("gamma_4 (top cutpoint)", post.draws["cut"][..., 3]),
        ("sigma", post.draws["sigma"]),
        ("rho", post.draws["rho"]),
        ("tau_zeta", post.draws["tau_zeta"]),
    ]
    colours = [BLUE, ORANGE, AQUA, YELLOW]
    fig, axes = plt.subplots(4, 2, figsize=(9, 8), sharex=True)
    for ax, (name, x) in zip(axes.ravel(), panels, strict=True):
        for c in range(x.shape[0]):
            ax.plot(x[c], color=colours[c % 4], lw=0.5, alpha=0.8, label=f"chain {c + 1}")
        ax.set_title(f"{name}   R-hat {rhat(x):.3f}, ESS {ess_bulk(x):.0f}", fontsize=8, loc="left")
    axes[0, 0].legend(ncol=4, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.45))
    for ax in axes[-1]:
        ax.set_xlabel("draw after warm-up")
    fig.suptitle("Trace plots, model with content, 4 chains", x=0.01, ha="left", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_trace.png")
    plt.close(fig)


# Inner edges of the harness bins; exactly 0 and exactly 1 get bins of their own.
HARNESS_EDGES = (0.5, 0.8, 0.9)
BIN_NAMES = ["0", "(0, 50)", "[50, 80)", "[80, 90)", "[90, 100)", "100"]


def harness_bins(h: Array) -> list[NDArray[np.bool_]]:
    # Each response lands in exactly one bin, so the counts add up to the total.
    inside = (h > 0) & (h < 1)
    cuts = (0.0, *HARNESS_EDGES, 1.0)
    middle = [inside & (h >= lo) & (h < hi) for lo, hi in zip(cuts[:-1], cuts[1:], strict=True)]
    return [h == 0, *middle, h == 1]


def calibration(posts: dict[Content, Posterior], d: Responses) -> list[str]:
    """E[my rating | harness] per harness bin, and the system-level picture."""
    lines = [
        "## Calibration: what a harness score is worth in my ratings",
        "",
        "Rows are ranges of the harness score of single responses. The model columns give",
        "E[my rating, 0-100] averaged over all responses in the range (posterior mean and",
        "95% interval). The last two columns use only the responses I rated: the model's",
        "value for those same responses, and my actual mean rating.",
        "",
        "| harness | responses | "
        + " | ".join(f"model ({LABEL[c]})" for c in posts)
        + " | model (with content), rated only | my ratings (n) |",
        "|---|---|" + "---|" * len(posts) + "---|---|",
    ]
    bins = harness_bins(d.harness)
    y = rating_to_100(d.human)
    scores = {c: p.response_scores() for c, p in posts.items()}
    curve: dict[Content, list[tuple[float, float, float]]] = {c: [] for c in posts}
    for name, b in zip(BIN_NAMES, bins, strict=True):
        cells = []
        for c in posts:
            per_draw = scores[c][:, b].mean(axis=1)
            curve[c].append(interval(per_draw))
            cells.append(fmt(per_draw))
        rated = b & d.rated
        cells.append(fmt(scores["linked"][:, rated].mean(axis=1)) if rated.any() else "-")
        mine = f"{y[rated].mean():.1f} ({rated.sum()})" if rated.any() else "-"
        lines.append(f"| {name} | {b.sum()} | " + " | ".join(cells) + f" | {mine} |")
    lines.append("")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    xpos = np.array([100 * d.harness[b].mean() for b in bins])
    for c, colour, ls in (("none", GREY, "--"), ("linked", BLUE, "-")):
        if c not in curve:
            continue
        arr = np.array(curve[c])
        ax1.fill_between(xpos, arr[:, 1], arr[:, 2], color=colour, alpha=0.18, lw=0)
        ax1.plot(
            xpos, arr[:, 0], color=colour, ls=ls, lw=2, marker="o", ms=4, label=f"model, {LABEL[c]}"
        )
    for b, x in zip(bins, xpos, strict=True):
        rated = b & d.rated
        if rated.sum() > 1:
            m, se = y[rated].mean(), y[rated].std(ddof=1) / np.sqrt(rated.sum())
            ax1.errorbar(x, m, yerr=1.96 * se, color=INK, fmt="s", ms=4, capsize=2, lw=1)
    ax1.plot([], [], "s", color=INK, ms=4, label="my ratings, mean ± 2 se")
    ax1.plot([0, 100], [0, 100], color=MUTED, lw=0.8, ls=":")
    ax1.set_xlabel("harness score of a response (bin mean)")
    ax1.set_ylabel("my rating, 0-100")
    ax1.set_title("Single responses: harness bin against my scale", loc="left", fontsize=9)
    ax1.legend(fontsize=7, loc="upper left")
    ax1.set_xlim(-3, 103)
    ax1.set_ylim(-3, 103)

    post = posts["linked"]
    md = post.data
    score = post.draws["score"].reshape(-1, len(md.systems))
    for j, s in enumerate(md.systems):
        h = 100 * d.harness[d.system_mask(s)].mean()
        m, lo, hi = interval(score[:, j])
        rated = s in RATED_SYSTEMS
        colour = ORANGE if rated else BLUE
        ax2.errorbar(h, m, yerr=[[m - lo], [hi - m]], color=colour, fmt="o", ms=4, capsize=2, lw=1)
        if rated:
            ax2.plot(h, human_mean(d, s), "s", mfc="none", mec=INK, ms=6)
            ax2.annotate(
                s, (h, m), xytext=(4, -10), textcoords="offset points", fontsize=6.5, color=MUTED
            )
    ax2.plot([], [], "o", color=ORANGE, ms=4, label="rated system, model 95% interval")
    ax2.plot([], [], "o", color=BLUE, ms=4, label="unrated system, model 95% interval")
    ax2.plot([], [], "s", mfc="none", mec=INK, ms=6, label="my mean rating (50 items)")
    ax2.plot([0, 100], [0, 100], color=MUTED, lw=0.8, ls=":")
    ax2.set_xlabel("harness mean over 165 items")
    ax2.set_ylabel("expected rating on my scale, 0-100")
    ax2.set_title("Systems: harness against the model (with content)", loc="left", fontsize=9)
    ax2.legend(fontsize=7, loc="upper left")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(-3, 103)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_calibration.png")
    plt.close(fig)
    return lines


def leaderboard(posts: dict[Content, Posterior], d: Responses) -> list[str]:
    md = posts["linked"].data
    score = {c: p.draws["score"].reshape(-1, len(md.systems)) for c, p in posts.items()}
    order = np.argsort(-score["linked"].mean(axis=0))
    lines = [
        "## Corrected leaderboard, all systems",
        "",
        "Expected rating on my 0-100 scale over all 165 items, posterior mean and 95%",
        "interval. 'harness' is the harness mean x 100 over the same items. 'mine' is my",
        "mean rating on my 50 items, so it's a check, not the same target.",
        "",
        "| system | rated | harness | "
        + " | ".join(f"model, {LABEL[c]}" for c in posts)
        + " | mine |",
        "|---|---|---|" + "---|" * len(posts) + "---|",
    ]
    for j in order:
        s = md.systems[j]
        rated = s in RATED_SYSTEMS
        h = 100 * d.harness[d.system_mask(s)].mean()
        cells = " | ".join(fmt(score[c][:, j]) for c in posts)
        mine = f"{human_mean(d, s):.1f}" if rated else ""
        lines.append(f"| {s} | {'yes' if rated else ''} | {h:.1f} | {cells} | {mine} |")
    lines.append("")

    lines += [
        "In-sample check on the rated systems, all on their 50 rated items. The model",
        "columns predict the mean of my ratings there.",
        "",
        "| system | harness | mine | " + " | ".join(f"model, {LABEL[c]}" for c in posts) + " |",
        "|---|---|---|" + "---|" * len(posts),
    ]
    for s in RATED_SYSTEMS:
        j = md.systems.index(s)
        m = d.system_mask(s) & d.rated
        cells = " | ".join(fmt(p.draws["rep50"][..., j].ravel()) for p in posts.values())
        lines.append(
            f"| {s} | {100 * d.harness[m].mean():.1f} | {human_mean(d, s):.1f} | {cells} |"
        )
    return lines + [""]


def loso(results: dict[tuple[Content, str], Posterior], d: Responses) -> list[str]:
    y = rating_to_100(d.human)
    x = ppi.features(d)
    lines = [
        "## Leave one system out",
        "",
        "For each rated system I hide its 50 ratings, refit, and predict my mean rating on",
        "those 50 items. Its scorer values stay in, like for a new system. The model's",
        "interval is the 95% predictive interval for the mean of 50 new ratings, so it",
        "includes my rating noise. The baselines have no interval:",
        "",
        "- harness: the harness mean on those items, x 100;",
        "- isotonic: an increasing map from harness score to my rating, fitted on the",
        "  other rated systems' ratings;",
        f"- ridge: the PPI cross-fit predictor (ridge, alpha = {RIDGE_ALPHA:g}, on scorer",
        "  features), fitted on the other rated systems.",
        "",
        "PPI itself can't take part: it needs ratings of the system it estimates.",
        "",
        "| system | truth | harness | isotonic | ridge | "
        + " | ".join(f"model, {LABEL[c]}" for c in MODELS)
        + " |",
        "|---|---|---|---|---|" + "---|" * len(MODELS),
    ]
    errors: dict[str, list[float]] = {k: [] for k in ["harness", "isotonic", "ridge", *MODELS]}
    covered = {c: 0 for c in MODELS}
    widths: dict[Content, list[float]] = {c: [] for c in MODELS}
    for s in RATED_SYSTEMS:
        held = d.system_mask(s) & d.rated
        train = d.rated & ~d.system_mask(s)
        truth = float(y[held].mean())
        h = float(100 * d.harness[held].mean())
        xs, fitted = isotonic(d.harness[train], y[train])
        iso = float(predict_isotonic(xs, fitted, d.harness[held]).mean())
        ridge = ppi.fit_ridge(x[train], y[train], RIDGE_ALPHA)
        rid = float(ridge.predict(x[held]).mean())
        cells = [f"{truth:.1f}", f"{h:.1f}", f"{iso:.1f}", f"{rid:.1f}"]
        errors["harness"].append(h - truth)
        errors["isotonic"].append(iso - truth)
        errors["ridge"].append(rid - truth)
        for c in MODELS:
            post = results[(c, s)]
            j = post.data.systems.index(s)
            m, lo, hi = interval(post.draws["rep50"][..., j].ravel())
            inside = lo <= truth <= hi
            covered[c] += inside
            widths[c].append(hi - lo)
            errors[c].append(m - truth)
            cells.append(f"{m:.1f} [{lo:.1f}, {hi:.1f}]{'' if inside else ' miss'}")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| method | mean abs. error | max abs. error | mean error (bias) "
        "| 95% interval covers | mean width |",
        "|---|---|---|---|---|---|",
    ]
    for k, e in errors.items():
        arr = np.array(e)
        name = f"model, {LABEL[k]}" if k in LABEL else k
        cov = f"{covered[k]} of {len(RATED_SYSTEMS)}" if k in covered else "-"
        wid = f"{np.mean(widths[k]):.1f}" if k in widths else "-"
        lines.append(
            f"| {name} | {np.abs(arr).mean():.1f} | {np.abs(arr).max():.1f} "
            f"| {arr.mean():+.1f} | {cov} | {wid} |"
        )
    return lines + [""]


def scorer_table(post: Posterior) -> list[str]:
    md = post.data
    lines = [
        "## Scorer parameters (model with content)",
        "",
        "x* = a + lambda q + noise with sd psi. psi is fixed at 1 for the probit scorers.",
        "lambda / psi is the signal-to-noise while the scorer isn't stuck at 0 or 1.",
        "'seen' counts the responses it reports on; the last two columns are the shares",
        "of those at 0 and at 1.",
        "",
        "| scorer | type | seen | a | lambda | psi | lambda / psi | at 0 | at 1 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    a, lam, psi = post.flat("a"), post.flat("lam"), post.flat("psi")
    for k, s in enumerate(md.scorers):
        rows = md.obs_k == k
        st = md.obs_status[rows]
        kind = "probit" if md.binary[k] else "Tobit"
        lines.append(
            f"| {s} | {kind} | {rows.sum()} | {a[:, k].mean():.2f} | {lam[:, k].mean():.2f} "
            f"| {psi[:, k].mean():.2f} | {(lam[:, k] / psi[:, k]).mean():.2f} "
            f"| {np.mean(st == FLOOR):.2f} | {np.mean(st == CEILING):.2f} |"
        )
    return lines + [""]


def information(post: Posterior, d: Responses) -> list[str]:
    """Fisher information about q from each scorer, against q, with system positions."""
    md = post.data
    q = post.q_flat()
    centre = q.mean(axis=1)
    a, lam, psi, cut = (post.thinned(n) for n in ("a", "lam", "psi", "cut"))
    grid = np.linspace(-3.5, 3.0, 261)
    lower, upper = md.lower, md.upper
    k_n = len(md.scorers)
    info = np.zeros((len(centre), k_n, len(grid)))
    for t in range(len(centre)):
        for k in range(k_n):
            info[t, k] = scorer_information(
                centre[t] + grid, a[t, k], lam[t, k], psi[t, k], lower[k], upper[k]
            )
    seen = np.bincount(md.obs_k, minlength=k_n) / md.n
    total = np.einsum("tkg,k->tg", info, seen)
    best_rating = np.array([rating_information(np.linspace(-2, 4, 241), c).max() for c in cut])

    sys_pos = np.array(
        [
            [q[t, md.system_idx == j].mean() - centre[t] for j in range(len(md.systems))]
            for t in range(len(centre))
        ]
    ).mean(axis=0)
    rated = [md.systems.index(s) for s in RATED_SYSTEMS]

    fig, axes = plt.subplots(3, 4, figsize=(11, 7), sharex=True)
    panels = [(md.scorers[k], info[:, k]) for k in range(k_n)] + [
        ("all scorers, average response", total)
    ]
    for ax, (name, x) in zip(axes.ravel(), panels, strict=True):
        lo, mid, hi = np.quantile(x, [0.05, 0.5, 0.95], axis=0)
        ax.fill_between(grid, lo, hi, color=BLUE, alpha=0.2, lw=0)
        ax.plot(grid, mid, color=BLUE, lw=1.6)
        ax.axhline(np.median(best_rating), color=ORANGE, lw=1, ls="--")
        top = max(hi.max(), np.median(best_rating)) * 1.1
        ax.set_ylim(0, top)
        for j, p in enumerate(sys_pos):
            ax.plot([p, p], [0, 0.06 * top], color=INK if j in rated else GREY, lw=1)
        ax.set_title(name, fontsize=8, loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("q, centred at the mean response")
    for ax in axes[:, 0]:
        ax.set_ylabel("Fisher information")
    fig.suptitle(
        "What one reading of each scorer says about q (median and 90% band). Dashed: one of my\n"
        "ratings at its best. Ticks: system means (dark: the ones I rated; gpt-oss-120b is the "
        "right-most).",
        x=0.01,
        ha="left",
        fontsize=9,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "model_information.png")
    plt.close(fig)

    lines = [
        "## Where each scorer is informative",
        "",
        "Fisher information about q in one reading of each scorer (posterior median),",
        "at the mean q of four rated systems. q is centred at the mean response; one unit",
        "of q is one sd of my rating noise. For comparison, one of my ratings carries at",
        f"most {np.median(best_rating):.2f}.",
        "",
        "| scorer | " + " | ".join(RATED_SYSTEMS[i] for i in SHOWN) + " |",
        "|---|" + "---|" * len(SHOWN),
    ]
    picks = [md.systems.index(RATED_SYSTEMS[i]) for i in SHOWN]
    for k in range(k_n + 1):
        name = md.scorers[k] if k < k_n else "all scorers, average response"
        x = info[:, k] if k < k_n else total
        med = np.median(x, axis=0)
        vals = [np.interp(sys_pos[j], grid, med) for j in picks]
        lines.append(f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    return lines + [""]


def ppc(posts: dict[Content, Posterior], d: Responses) -> list[str]:
    """Replicate the data from the posterior and compare with what I saw."""
    rng = np.random.default_rng(2024)
    md = posts["linked"].data
    k_n = len(md.scorers)
    obs_floor = np.array([np.mean(md.obs_status[md.obs_k == k] == FLOOR) for k in range(k_n)])
    obs_ceil = np.array([np.mean(md.obs_status[md.obs_k == k] == CEILING) for k in range(k_n)])
    rated_rows = {s: d.system_mask(s) & d.rated for s in RATED_SYSTEMS}
    obs_counts = {
        s: np.bincount(md.y[m], minlength=N_CATEGORIES + 1)[1:] / m.sum()
        for s, m in rated_rows.items()
    }
    obs_harness = np.array([100 * d.harness[d.system_mask(s)].mean() for s in md.systems])

    rep: dict[Content, dict[str, list[Array]]] = {}
    for c, post in posts.items():
        out: dict[str, list[Array]] = {"floor": [], "ceil": [], "harness": []}
        out.update({s: [] for s in RATED_SYSTEMS})
        for truth in posterior_truths(post, rng)[::2]:
            sim: ModelData = simulate(post.data, truth, rng)
            st, k = sim.obs_status, sim.obs_k
            out["floor"].append(
                np.bincount(k, st == FLOOR, minlength=k_n) / np.bincount(k, minlength=k_n)
            )
            out["ceil"].append(
                np.bincount(k, st == CEILING, minlength=k_n) / np.bincount(k, minlength=k_n)
            )
            h = harness_score(scores_matrix(sim), sim.scorers)
            out["harness"].append(
                100 * np.bincount(sim.system_idx, h) / np.bincount(sim.system_idx)
            )
            for s, m in rated_rows.items():
                out[s].append(np.bincount(sim.y[m], minlength=N_CATEGORIES + 1)[1:] / m.sum())
        rep[c] = out

    def band(x: list[Array]) -> tuple[Array, Array]:
        arr = np.array(x)
        lo, hi = np.quantile(arr, [0.025, 0.975], axis=0)
        return lo, hi

    lines = [
        "## Posterior predictive checks",
        "",
        "Fake data from the posterior (new q from theta + beta + noise, then new scorer",
        "values and ratings). Each cell is the 95% range of the fake statistic. '!' marks",
        "a real value outside it.",
        "",
        "### Share of each scorer's readings at 0 and at 1",
        "",
        "| scorer | at 0: seen | "
        + " | ".join(f"{LABEL[c]}" for c in posts)
        + " | at 1: seen | "
        + " | ".join(f"{LABEL[c]}" for c in posts)
        + " |",
        "|---|---|" + "---|" * len(posts) + "---|" + "---|" * len(posts),
    ]
    for k, s in enumerate(md.scorers):
        cells = [f"{obs_floor[k]:.2f}"]
        for c in posts:
            lo, hi = band(rep[c]["floor"])
            flag = "" if lo[k] <= obs_floor[k] <= hi[k] else " !"
            cells.append(f"[{lo[k]:.2f}, {hi[k]:.2f}]{flag}")
        cells.append(f"{obs_ceil[k]:.2f}")
        for c in posts:
            lo, hi = band(rep[c]["ceil"])
            flag = "" if lo[k] <= obs_ceil[k] <= hi[k] else " !"
            cells.append(f"[{lo[k]:.2f}, {hi[k]:.2f}]{flag}")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### My rating distribution per rated system",
        "",
        "Share of the 50 ratings at 1, 2, 3, 4, 5.",
        "",
        "| system | model | 1 | 2 | 3 | 4 | 5 |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in RATED_SYSTEMS:
        lines.append(f"| {s} | seen | " + " | ".join(f"{v:.2f}" for v in obs_counts[s]) + " |")
        for c in posts:
            lo, hi = band(rep[c][s])
            cells = [
                f"[{lo[i]:.2f}, {hi[i]:.2f}]{'' if lo[i] <= obs_counts[s][i] <= hi[i] else ' !'}"
                for i in range(N_CATEGORIES)
            ]
            lines.append(f"| | {LABEL[c]} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "### Harness mean per system (0-100), recomputed from replicated scorer values",
        "",
        "| system | seen | " + " | ".join(LABEL[c] for c in posts) + " |",
        "|---|---|" + "---|" * len(posts),
    ]
    for j, s in enumerate(md.systems):
        cells = []
        for c in posts:
            lo, hi = band(rep[c]["harness"])
            cells.append(
                f"[{lo[j]:.1f}, {hi[j]:.1f}]{'' if lo[j] <= obs_harness[j] <= hi[j] else ' !'}"
            )
        lines.append(f"| {s} | {obs_harness[j]:.1f} | " + " | ".join(cells) + " |")
    lines.append("")

    n_rated = len(RATED_SYSTEMS)
    fig = plt.figure(figsize=(12, 6.5))
    gs = fig.add_gridspec(2, 2 * n_rated, height_ratios=[1.1, 1])
    for col, (name, obs, key) in enumerate(
        [("share at 0", obs_floor, "floor"), ("share at 1", obs_ceil, "ceil")]
    ):
        ax = fig.add_subplot(gs[0, n_rated * col : n_rated * (col + 1)])
        ypos = np.arange(k_n)
        for off, c, colour in ((-0.15, "none", GREY), (0.15, "linked", BLUE)):
            lo, hi = band(rep[c][key])
            ax.hlines(ypos + off, lo, hi, color=colour, lw=3, label=f"replicated, {LABEL[c]}")
        ax.plot(obs, ypos, "o", color=INK, ms=4, label="seen")
        ax.set_yticks(ypos, md.scorers if col == 0 else [""] * k_n)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(f"Scorers: {name}", loc="left", fontsize=9)
        if col == 1:
            ax.legend(fontsize=7, loc="upper left")
    for i, s in enumerate(RATED_SYSTEMS):
        ax = fig.add_subplot(gs[1, 2 * i : 2 * i + 2])
        cats = np.arange(1, N_CATEGORIES + 1)
        for off, c, colour in ((-0.15, "none", GREY), (0.15, "linked", BLUE)):
            lo, hi = band(rep[c][s])
            ax.vlines(cats + off, lo, hi, color=colour, lw=3)
        ax.plot(cats, obs_counts[s], "o", color=INK, ms=4)
        ax.set_title(s, fontsize=7.5, loc="left")
        ax.set_xticks(cats)
        ax.set_ylim(0, 1)
        if i == 0:
            ax.set_ylabel("share of my 50 ratings")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("rating")
    fig.suptitle(
        "Posterior predictive checks: black = seen, bars = 95% of replicated data "
        "(grey one factor, blue with content)",
        x=0.01,
        ha="left",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "model_ppc.png")
    plt.close(fig)
    return lines


def content_summary(post: Posterior) -> list[str]:
    md = post.data
    rated = [md.systems.index(s) for s in RATED_SYSTEMS]
    zeta = post.flat("zeta")
    theta = post.flat("theta")
    lines = [
        "## The content term",
        "",
        "zeta is the part of a system's quality that I see and the scorers don't, in units",
        "of my rating noise. Across systems, zeta ~ N(mu_zeta + rho theta, tau_zeta^2).",
        "",
        f"- rho = {fmt(post.flat('rho'))}",
        f"- mu_zeta = {fmt(post.flat('mu_zeta'))}",
        f"- tau_zeta = {fmt(post.flat('tau_zeta'))}",
        f"- sigma (response-level spread of q) = {fmt(post.flat('sigma'))}",
        "",
        "| system | theta | zeta |",
        "|---|---|---|",
    ]
    for j in rated:
        lines.append(f"| {md.systems[j]} | {fmt(theta[:, j])} | {fmt(zeta[:, j])} |")
    return lines + [""]


def main() -> None:
    style()
    FIGURES.mkdir(exist_ok=True)
    RESULTS.parent.mkdir(exist_ok=True)
    d = load()

    jobs: list[tuple[Content, tuple[str, ...], int, int]] = [
        (c, (), 100 + i, DRAWS) for i, c in enumerate(MODELS)
    ]
    jobs += [
        (c, (s,), 200 + 10 * i + j, LOSO_DRAWS)
        for i, s in enumerate(RATED_SYSTEMS)
        for j, c in enumerate(MODELS)
    ]
    with ProcessPoolExecutor() as pool:
        fits = list(pool.map(run, jobs))
    posts = {c: fits[i] for i, c in enumerate(MODELS)}
    held = {(job[0], job[1][0]): f for job, f in zip(jobs[2:], fits[2:], strict=True)}

    lines = [
        "# Measurement model results",
        "",
        "Written by `scripts/fit_model.py`; don't edit by hand. The model and every update",
        "in the sampler are explained in `docs/model.md`. Sampler checks on simulated data",
        "are in `results/model_checks.md`.",
        "",
        f"Data: {len(d.systems)} systems x {len(d.items)} items = {d.n} responses, "
        f"{int(d.rated.sum())} of them rated by me.",
        "",
        "Two versions of the model. 'one factor': my rating and the scorers see the same",
        "quality q. 'with content': my rating also sees a per-system term zeta.",
        "",
        "## Sampler",
        "",
        f"{CHAINS} chains, {WARMUP} warm-up sweeps and {DRAWS} kept sweeps each.",
        "",
    ]
    for c, post in posts.items():
        sweeps = CHAINS * (WARMUP + DRAWS)
        lines += [
            f"### {LABEL[c]}",
            "",
            f"{post.seconds:.0f} s for {sweeps} sweeps "
            f"({1000 * post.seconds / sweeps:.1f} ms a sweep, "
            f"run alongside the other fits). Cutpoint Metropolis acceptance "
            f"{', '.join(f'{x:.2f}' for x in post.accept_rate)}.",
            "",
            *diagnostics(post),
            "",
        ]
    trace_figure(posts["linked"], d)
    lines += leaderboard(posts, d)
    lines += loso(held, d)
    lines += calibration(posts, d)
    lines += content_summary(posts["linked"])
    lines += scorer_table(posts["linked"])
    lines += information(posts["linked"], d)
    lines += ppc(posts, d)
    RESULTS.write_text("\n".join(lines))
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
