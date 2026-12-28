from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy import stats

from evalmeasure.data import load
from evalmeasure.mcmc import ess_bulk, rhat
from evalmeasure.model import (
    Content,
    ModelData,
    Posterior,
    Priors,
    expected_rating,
    fit,
    prepare,
)
from evalmeasure.simulate import (
    Truth,
    draw_from_prior,
    simulate,
    toy_design,
    truth_from_posterior,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "model_checks.md"
FIGURES = ROOT / "figures"

SBC_RUNS = 400
SBC_WARMUP = 500
SBC_DRAWS = 2000
SBC_THIN = 20  # keep every 20th draw so the kept draws are close to independent
SBC_BINS = 10

BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e"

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


def true_scores(truth: Truth, system_idx: NDArray[np.int64], n_sys: int) -> Array:
    """Each system's expected 0-100 rating, worked out from the true q and zeta."""
    e = expected_rating(truth.q + truth.zeta[system_idx], truth.cut)
    out: Array = np.bincount(system_idx, e, minlength=n_sys) / np.bincount(
        system_idx, minlength=n_sys
    )
    return out


RECOVERY_SETS = 3


def recovery_rows(post: Posterior, truth: Truth) -> list[tuple[str, Array, Array]]:
    """(name, true values, posterior draws) for each group of parameters."""
    d = post.data
    rated = _rated(d)
    return [
        ("theta (systems)", truth.theta, post.flat("theta")),
        ("beta (items)", truth.beta, post.flat("beta")),
        ("cutpoints gamma_2..4", truth.cut[1:], post.flat("cut")[:, 1:]),
        ("a (scorer intercepts)", truth.a, post.flat("a")),
        ("lambda (scorer slopes)", truth.lam, post.flat("lam")),
        ("psi (Tobit scorers)", truth.psi[~d.binary], post.flat("psi")[:, ~d.binary]),
        ("sigma", np.array([truth.sigma]), post.flat("sigma")[:, None]),
        (
            "lambda x sigma (no overall scale)",
            truth.lam * truth.sigma,
            post.flat("lam") * post.flat("sigma")[:, None],
        ),
        ("zeta (rated systems)", truth.zeta[rated], post.flat("zeta")[:, rated]),
        (
            "system scores (0-100)",
            true_scores(truth, d.system_idx, len(d.systems)),
            post.flat("score"),
        ),
    ]


def recovery_fit(seed: int) -> tuple[Posterior, Truth]:
    """Fake data shaped like mine, from parameters near my real posterior, then a fit."""
    rng = np.random.default_rng(seed)
    real = fit(prepare(load()), chains=2, warmup=500, draws=500, seed=seed + 1)
    truth = truth_from_posterior(real, rng)
    fake = simulate(real.data, truth, rng)
    return fit(fake, chains=4, warmup=1000, draws=1000, seed=seed + 2), truth


def recovery() -> tuple[list[str], Posterior]:
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(recovery_fit, [31 + 10 * i for i in range(RECOVERY_SETS)]))
    lines = [
        "## Parameter recovery on data shaped like mine",
        "",
        "I set every parameter to its posterior mean from a quick fit to my data, drew a",
        "new q, and simulated ratings and scorer values with the same missing pattern as",
        "my data. Then I fitted the model (4 chains, 1000 + 1000 sweeps). I did this for",
        f"{RECOVERY_SETS} simulated data sets. The counts add up over all of them. About",
        "50% and 90% of true values should land inside the 50% and 90% intervals.",
        "z is (posterior mean - truth) / posterior sd.",
        "",
        "| parameters | values | inside 50% | inside 90% | mean z | mean abs. z | max R-hat |",
        "|---|---|---|---|---|---|---|",
    ]
    per_run = [recovery_rows(post, truth) for post, truth in runs]
    for g, (name, _, _) in enumerate(per_run[0]):
        n = in50 = in90 = 0
        zs: list[Array] = []
        for rows in per_run:
            _, true, draws = rows[g]
            lo50, hi50 = np.quantile(draws, [0.25, 0.75], axis=0)
            lo90, hi90 = np.quantile(draws, [0.05, 0.95], axis=0)
            zs.append((draws.mean(axis=0) - true) / draws.std(axis=0))
            n += len(true)
            in50 += int(np.sum((true >= lo50) & (true <= hi50)))
            in90 += int(np.sum((true >= lo90) & (true <= hi90)))
        z = np.concatenate(zs)
        worst = max(_rhat(post, name) for post, _ in runs)
        lines.append(
            f"| {name} | {n} | {in50} ({100 * in50 / n:.0f}%) | {in90} ({100 * in90 / n:.0f}%) "
            f"| {z.mean():+.2f} | {np.abs(z).mean():.2f} | {worst:.3f} |"
        )

    post, truth = runs[0]
    score = post.flat("score")
    true = true_scores(truth, post.data.system_idx, len(post.data.systems))
    lines += [
        "",
        "System scores in the first data set (true, then posterior mean and 90% interval):",
        "",
        "| system | rated | true | model |",
        "|---|---|---|---|",
    ]
    rated = _rated(post.data)
    for j, s in enumerate(post.data.systems):
        lo, hi = np.quantile(score[:, j], [0.05, 0.95])
        lines.append(
            f"| {s} | {'yes' if rated[j] else ''} | {true[j]:.1f} "
            f"| {score[:, j].mean():.1f} [{lo:.1f}, {hi:.1f}] |"
        )
    lines.append("")
    _recovery_figure(per_run[0])
    return lines, post


def _rated(data: ModelData) -> NDArray[np.bool_]:
    out: NDArray[np.bool_] = np.isin(
        np.arange(len(data.systems)), np.unique(data.system_idx[data.rated])
    )
    return out


def _rhat(post: Posterior, name: str) -> float:
    key = {
        "theta (systems)": "theta",
        "beta (items)": "beta",
        "cutpoints gamma_2..4": "cut",
        "a (scorer intercepts)": "a",
        "lambda (scorer slopes)": "lam",
        "psi (Tobit scorers)": "psi",
        "sigma": "sigma",
        "lambda x sigma (no overall scale)": "lam",
        "zeta (rated systems)": "zeta",
        "system scores (0-100)": "score",
    }[name]
    x = post.draws[key]
    cols = x.reshape(x.shape[0], x.shape[1], -1)
    values = [rhat(cols[..., j]) for j in range(cols.shape[-1])]
    return float(np.nanmax(values))


def _recovery_figure(rows: list[tuple[str, Array, Array]]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    picks = [0, 1, 4, 7, 8, 9]
    for ax, i in zip(axes.ravel(), picks, strict=True):
        name, true, draws = rows[i]
        mean = draws.mean(axis=0)
        lo, hi = np.quantile(draws, [0.05, 0.95], axis=0)
        ax.vlines(true, lo, hi, color=BLUE, lw=1, alpha=0.6)
        ax.plot(true, mean, "o", color=BLUE, ms=2.5)
        span = [min(true.min(), lo.min()), max(true.max(), hi.max())]
        ax.plot(span, span, color=MUTED, lw=0.8, ls=":")
        ax.set_title(name, loc="left", fontsize=8.5)
        ax.set_xlabel("true value")
    for ax in axes[:, 0]:
        ax.set_ylabel("posterior mean and 90% interval")
    fig.suptitle("Recovery on simulated data shaped like mine", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_recovery.png")
    plt.close(fig)


SBC_NAMES = [
    "mu_theta",
    "tau_theta",
    "sigma",
    "tau_beta",
    "theta, rated system",
    "theta, unrated system",
    "beta, first item",
    "gamma_2",
    "gamma_4",
    "a, Tobit scorer",
    "lambda, Tobit scorer",
    "psi, Tobit scorer",
    "lambda, probit scorer",
    "rho",
    "tau_zeta",
    "score, unrated system",
]


def _sbc_values(get: dict[str, Array]) -> Array:
    """The SBC quantities from a dict of (draws, ...) arrays, as (draws, 16)."""
    return np.column_stack(
        [
            get["mu_theta"],
            get["tau_theta"],
            get["sigma"],
            get["tau_beta"],
            get["theta"][:, 0],
            get["theta"][:, -1],
            get["beta"][:, 0],
            get["cut"][:, 1],
            get["cut"][:, 3],
            get["a"][:, 0],
            get["lam"][:, 0],
            get["psi"][:, 0],
            get["lam"][:, -1],
            get["rho"],
            get["tau_zeta"],
            get["score"][:, -1],
        ]
    )


# For the gp model. In toy_design's 8 systems, 0-3 are rated, 7 is an unrated copy of
# the rated 1 (same family and size), and 4 is in a family with nothing rated.
SBC_GP_NAMES = [
    "mu_theta",
    "tau_theta",
    "sigma",
    "theta, rated system",
    "theta, unrated system",
    "gamma_2",
    "lambda, Tobit scorer",
    "rho",
    "mu_zeta",
    "tau_zeta",
    "eps",
    "ell",
    "zeta, rated system",
    "score, rated system",
    "score, unrated copy of a rated one",
    "score, unrated, no rated relative",
]


def _sbc_gp_values(get: dict[str, Array]) -> Array:
    return np.column_stack(
        [
            get["mu_theta"],
            get["tau_theta"],
            get["sigma"],
            get["theta"][:, 0],
            get["theta"][:, -1],
            get["cut"][:, 1],
            get["lam"][:, 0],
            get["rho"],
            get["mu_zeta"],
            get["tau_zeta"],
            get["eps"],
            get["ell"],
            get["zeta"][:, 0],
            get["score"][:, 0],
            get["score"][:, 7],
            get["score"][:, 4],
        ]
    )


def sbc_run(job: tuple[Content, int]) -> tuple[NDArray[np.int64], float]:
    """One SBC replication: draw a truth from the prior, simulate, fit, rank the truth."""
    content, seed = job
    values = _sbc_gp_values if content == "gp" else _sbc_values
    rng = np.random.default_rng(seed)
    template = toy_design(rng)
    priors = Priors()
    truth = draw_from_prior(template, priors, content, rng)
    data = simulate(template, truth, rng)
    post = fit(data, chains=1, warmup=SBC_WARMUP, draws=SBC_DRAWS, seed=seed, content=content)
    kept = {k: v[0, ::SBC_THIN] for k, v in post.draws.items()}
    draws = values(kept)
    true_get = {
        "mu_theta": np.array([truth.mu_theta]),
        "tau_theta": np.array([truth.tau_theta]),
        "sigma": np.array([truth.sigma]),
        "tau_beta": np.array([truth.tau_beta]),
        "theta": truth.theta[None],
        "beta": truth.beta[None],
        "cut": truth.cut[None],
        "a": truth.a[None],
        "lam": truth.lam[None],
        "psi": truth.psi[None],
        "rho": np.array([truth.rho]),
        "mu_zeta": np.array([truth.mu_zeta]),
        "tau_zeta": np.array([truth.tau_zeta]),
        "eps": np.array([truth.eps]),
        "ell": np.array([truth.ell]),
        "zeta": truth.zeta[None],
        "score": true_scores(truth, data.system_idx, len(data.systems))[None],
    }
    true = values(true_get)[0]
    ranks = (draws < true).sum(axis=0)
    return ranks.astype(np.int64), post.seconds


def sbc(content: Content) -> list[str]:
    names = SBC_GP_NAMES if content == "gp" else SBC_NAMES
    # the gp runs get their own seeds, so the linked results stay as they were
    first = 5000 if content == "gp" else 1000
    jobs = [(content, seed) for seed in range(first, first + SBC_RUNS)]
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(sbc_run, jobs, chunksize=10))
    ranks = np.array([r for r, _ in out])
    seconds = np.array([s for _, s in out])
    n_kept = SBC_DRAWS // SBC_THIN
    edges = np.linspace(0, n_kept + 1, SBC_BINS + 1)

    if content == "gp":
        title = "## Simulation-based calibration, GP over systems"
        design = [
            "The same design for the model with a kernel over systems (docs/gp.md). Its",
            "8 systems come in three families; systems 6 and 7 are unrated copies of the",
            "rated 0 and 1, and 4 and 5 are a family with nothing rated. Every parameter,",
            "eps and ell included, is drawn from its prior.",
            "",
        ]
    else:
        title = "## Simulation-based calibration"
        design = []
    lines = [
        title,
        "",
        *design,
        f"Talts et al. (2018). {SBC_RUNS} times: draw every parameter from the prior, simulate",
        "a small data set (8 systems x 20 items, 4 systems rated on 10 items, 2 Tobit and",
        f"2 probit scorers, about 20% of scorer values missing), fit one chain ({SBC_WARMUP}",
        f"warm-up, {SBC_DRAWS} draws, every {SBC_THIN}th kept, so {n_kept} draws), and",
        "record how many draws fall below the true value. If the sampler draws from the",
        f"right posterior that rank is uniform on 0..{n_kept}. The p-value is a chi-square",
        f"test of uniformity over {SBC_BINS} bins. With 16 tests, one p under 0.05 is",
        "expected by chance.",
        "",
        f"Mean time per fit: {seconds.mean():.2f} s.",
        "",
        "| quantity | chi-square p | mean rank / " + str(n_kept) + " |",
        "|---|---|---|",
    ]
    pvals = []
    for j, name in enumerate(names):
        counts, _ = np.histogram(ranks[:, j], bins=edges)
        p = float(stats.chisquare(counts).pvalue)
        pvals.append(p)
        lines.append(f"| {name} | {p:.3f} | {ranks[:, j].mean() / n_kept:.3f} |")
    lines.append("")

    fig, axes = plt.subplots(4, 4, figsize=(10, 8), sharex=True)
    expect = SBC_RUNS / SBC_BINS
    band = stats.binom.ppf([0.005, 0.995], SBC_RUNS, 1 / SBC_BINS)
    for j, ax in enumerate(axes.ravel()):
        counts, _ = np.histogram(ranks[:, j], bins=edges)
        ax.axhspan(band[0], band[1], color=GREY, alpha=0.2, lw=0)
        ax.axhline(expect, color=MUTED, lw=0.8)
        ax.bar(edges[:-1], counts, width=np.diff(edges) * 0.9, align="edge", color=BLUE)
        ax.set_title(f"{names[j]}  (p {pvals[j]:.2f})", fontsize=7.5, loc="left")
        ax.set_yticks([0, int(expect), int(2 * expect)])
    for ax in axes[-1]:
        ax.set_xlabel("rank of the true value")
    fig.suptitle(
        "SBC rank histograms. Grey band: 99% range for each bar if the ranks are uniform.",
        x=0.01,
        ha="left",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(FIGURES / ("gp_sbc.png" if content == "gp" else "model_sbc.png"))
    plt.close(fig)
    return lines


def main() -> None:
    style()
    RESULTS.parent.mkdir(exist_ok=True)
    rec, post = recovery()
    lines = [
        "# Sampler checks",
        "",
        "Written by `scripts/check_model.py`; don't edit by hand. The recovery check and",
        "the first SBC use the model with content, which has every update the one-factor",
        "version has and more. The second SBC is for the GP over systems.",
        "",
        *rec,
        f"Worst ESS among the system scores in the recovery fit: "
        f"{min(ess_bulk(post.draws['score'][..., j]) for j in range(len(post.data.systems))):.0f}.",
        "",
        *sbc("linked"),
        *sbc("gp"),
    ]
    RESULTS.write_text("\n".join(lines))
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
