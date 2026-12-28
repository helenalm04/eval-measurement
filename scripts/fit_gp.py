"""The GP over systems (docs/gp.md): fit it next to the content model, compare their
leaderboards, and test both on systems whose ratings are held out.

Plotting and table helpers come from fit_model, imported inside the functions that use
them, so the worker processes don't each load matplotlib (my laptop runs out of memory)."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from evalmeasure.data import RATED_SYSTEMS, SYSTEM_INFO, Responses, load, rating_to_100
from evalmeasure.model import Content, Posterior, fit, prepare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "gp.md"
FIGURES = ROOT / "figures"

CHAINS, WARMUP, DRAWS, LOSO_DRAWS = 4, 1000, 2000, 1000
WORKERS = 4
MODELS: tuple[Content, ...] = ("linked", "gp")
LABEL = {"linked": "with content", "gp": "GP over systems"}
# The same seeds as scripts/fit_model.py, so the content model's fits here are exactly
# the ones in results/model.md.
FULL_SEED = {"linked": 101, "gp": 102}
LOSO_SEED = {"linked": 1, "gp": 2}  # added to 200 + 10 i for the i-th rated system
# Held out together: every rated variant of one base model, and the two gpt-oss systems.
GROUPS = {
    "Qwen2.5-0.5B": ("base05-zeroshot", "sft05-all"),
    "salamandra-2b": ("salamandra-2b", "sala-mixed"),
    "gpt-oss": ("gpt-oss-20b", "gpt-oss-120b"),
}

Array = NDArray[np.float64]
Job = tuple[Content, tuple[str, ...], int, int]


def run(job: Job) -> Posterior:
    content, hide, seed, draws = job
    data = prepare(load(), hide=hide)
    # nothing here needs the response-level q, so keep one draw per chain of it
    return fit(
        data,
        chains=CHAINS,
        warmup=WARMUP,
        draws=draws,
        seed=seed,
        content=content,
        q_every=draws,
    )


def width(x: Array) -> Array:
    lo, hi = np.quantile(x, [0.025, 0.975], axis=0)
    out: Array = hi - lo
    return out


def relatives(
    md_family: NDArray[np.int64], md_size: Array, systems: tuple[str, ...], j: int
) -> str:
    """The rated systems in j's family; 'variant' when they share its base model."""
    out = []
    for r in RATED_SYSTEMS:
        i = systems.index(r)
        if md_family[i] == md_family[j]:
            out.append(f"{r}{' (variant)' if md_size[i] == md_size[j] else ''}")
    return ", ".join(out) or "-"


def leaderboard(posts: dict[Content, Posterior], d: Responses) -> list[str]:
    from fit_model import fmt, human_mean

    md = posts["gp"].data
    score = {c: p.flat("score") for c, p in posts.items()}
    order = np.argsort(-score["gp"].mean(axis=0))
    w = {c: width(s) for c, s in score.items()}
    lines = [
        "## Leaderboard",
        "",
        "Expected rating on my 0-100 scale over all 165 items, posterior mean and 95%",
        "interval, and the interval's width. 'mine' is my mean rating on my 50 items.",
        "'rated relatives' are the rated systems in the same family; '(variant)' marks",
        "one with the same base model.",
        "",
        "| system | harness | with content | width | GP over systems | width | mine "
        "| rated relatives |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for j in order:
        s = md.systems[j]
        h = 100 * d.harness[d.system_mask(s)].mean()
        mine = f"{human_mean(d, s):.1f}" if s in RATED_SYSTEMS else ""
        rel = "rated" if s in RATED_SYSTEMS else relatives(md.family, md.log_size, md.systems, j)
        lines.append(
            f"| {s} | {h:.1f} | {fmt(score['linked'][:, j])} | {w['linked'][j]:.1f} "
            f"| {fmt(score['gp'][:, j])} | {w['gp'][j]:.1f} | {mine} | {rel} |"
        )
    unrated = [j for j, s in enumerate(md.systems) if s not in RATED_SYSTEMS]
    variants = [j for j in unrated if "variant" in relatives(md.family, md.log_size, md.systems, j)]
    lines += [
        "",
        "Mean width over the unrated systems: "
        f"{w['linked'][unrated].mean():.1f} with content, "
        f"{w['gp'][unrated].mean():.1f} with the GP. "
        f"Over the {len(variants)} that are variants of a rated base model: "
        f"{w['linked'][variants].mean():.1f} and {w['gp'][variants].mean():.1f}.",
        "",
    ]
    return lines


def kernel(posts: dict[Content, Posterior]) -> list[str]:
    from fit_model import fmt

    post = posts["gp"]
    md = post.data
    eps, ell = post.flat("eps"), post.flat("ell")
    prior_ell = np.exp(np.random.default_rng(0).normal(0.0, 0.5, 100_000))

    def corr(a: str, b: str) -> Array:
        """Prior correlation of two systems' zeta, one value per posterior draw."""
        i, j = md.systems.index(a), md.systems.index(b)
        if md.family[i] != md.family[j]:
            return np.zeros_like(eps)
        gap = md.log_size[i] - md.log_size[j]
        out: Array = (1 - eps) * np.exp(-0.5 * (gap / ell) ** 2)
        return out

    lines = [
        "## The kernel",
        "",
        "Posterior mean and 95% interval.",
        "",
        "| parameter | prior | posterior |",
        "|---|---|---|",
        f"| eps | Beta(1, 1): 0.5 [0.03, 0.98] | {fmt(eps)} |",
        f"| ell | log ell ~ N(0, 0.5^2): {fmt(prior_ell)} | {fmt(ell)} |",
        f"| tau_zeta | IG(2, 0.5) on its square | {fmt(post.flat('tau_zeta'))} |",
        f"| rho | N(0, 1) | {fmt(post.flat('rho'))} |",
        f"| mu_zeta | N(0, 1) | {fmt(post.flat('mu_zeta'))} |",
        "",
        "For comparison, the content model has tau_zeta = "
        f"{fmt(posts['linked'].flat('tau_zeta'))} and rho = {fmt(posts['linked'].flat('rho'))}.",
        "",
        "What that kernel means for pairs of systems: the prior correlation of their",
        "content terms.",
        "",
        "| pair | sizes | correlation |",
        "|---|---|---|",
    ]
    for a, b in [
        ("base05-zeroshot", "sft05-all"),
        ("salamandra-2b", "sala-mixed"),
        ("base05-zeroshot", "base-fewshot"),
        ("base-fewshot", "qwen7b-base"),
        ("salamandra-2b", "salamandra-7b"),
        ("gpt-oss-20b", "gpt-oss-120b"),
    ]:
        sizes = f"{SYSTEM_INFO[a][1]:g}B, {SYSTEM_INFO[b][1]:g}B"
        lines.append(f"| {a}, {b} | {sizes} | {fmt(corr(a, b))} |")
    return lines + [""]


def predicted(post: Posterior, s: str) -> tuple[float, float, float]:
    from fit_model import interval

    return interval(post.draws["rep50"][..., post.data.systems.index(s)].ravel())


def loso(held: dict[tuple[Content, str], Posterior], d: Responses) -> list[str]:
    y = rating_to_100(d.human)
    lines = [
        "## Leave one system out",
        "",
        "For each rated system I hide its 50 ratings, refit, and predict my mean rating",
        "on those 50 items: the 95% predictive interval for the mean of 50 new ratings,",
        "as in results/model.md. The content model's column is the same as there.",
        "",
        "| system | mine | harness | with content | GP over systems |",
        "|---|---|---|---|---|",
    ]
    err: dict[Content, list[float]] = {c: [] for c in MODELS}
    cover = {c: 0 for c in MODELS}
    widths: dict[Content, list[float]] = {c: [] for c in MODELS}
    for s in RATED_SYSTEMS:
        rows = d.system_mask(s) & d.rated
        truth = float(y[rows].mean())
        cells = [s, f"{truth:.1f}", f"{100 * d.harness[rows].mean():.1f}"]
        for c in MODELS:
            m, lo, hi = predicted(held[(c, s)], s)
            inside = lo <= truth <= hi
            err[c].append(m - truth)
            cover[c] += inside
            widths[c].append(hi - lo)
            cells.append(f"{m:.1f} [{lo:.1f}, {hi:.1f}]{'' if inside else ' miss'}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "| model | mean abs. error | max abs. error | mean error | 95% interval covers "
        "| mean width |",
        "|---|---|---|---|---|---|",
    ]
    for c in MODELS:
        e = np.array(err[c])
        lines.append(
            f"| {LABEL[c]} | {np.abs(e).mean():.1f} | {np.abs(e).max():.1f} | {e.mean():+.1f} "
            f"| {cover[c]} of {len(RATED_SYSTEMS)} | {np.mean(widths[c]):.1f} |"
        )
    return lines + [""]


def group_loso(
    grouped: dict[tuple[Content, str], Posterior],
    held: dict[tuple[Content, str], Posterior],
    d: Responses,
) -> list[str]:
    y = rating_to_100(d.human)
    lines = [
        "## Leave a whole group out",
        "",
        "In leave-one-system-out the GP can lean on a held-out system's rated relatives.",
        "Here I hide a whole group at once: both rated variants of one base model, or",
        "both gpt-oss systems. The last column repeats the GP's leave-one-system-out",
        "prediction for comparison.",
        "",
        "| group | system | mine | with content | GP over systems | GP, only this one out |",
        "|---|---|---|---|---|---|",
    ]
    for name, members in GROUPS.items():
        for s in members:
            truth = float(y[d.system_mask(s) & d.rated].mean())
            cells = [name, s, f"{truth:.1f}"]
            for post in (grouped[("linked", name)], grouped[("gp", name)], held[("gp", s)]):
                m, lo, hi = predicted(post, s)
                miss = "" if lo <= truth <= hi else " miss"
                cells.append(f"{m:.1f} [{lo:.1f}, {hi:.1f}]{miss}")
            lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


def figure(posts: dict[Content, Posterior], d: Responses) -> None:
    import matplotlib.pyplot as plt
    from fit_model import BLUE, GREY, INK, human_mean, interval, style

    style()
    md = posts["gp"].data
    score = {c: posts[c].flat("score") for c in MODELS}
    order = np.argsort(score["gp"].mean(axis=0))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for pos, j in enumerate(order):
        s = md.systems[j]
        for off, c, colour in ((0.17, "linked", GREY), (-0.17, "gp", BLUE)):
            m, lo, hi = interval(score[c][:, j])
            ax.hlines(pos + off, lo, hi, color=colour, lw=2.5)
            ax.plot(m, pos + off, "o", color=colour, ms=3.5)
        if s in RATED_SYSTEMS:
            ax.plot(human_mean(d, s), pos, "s", mfc="none", mec=INK, ms=6)
    ax.set_yticks(np.arange(len(order)), [md.systems[j] for j in order], fontsize=7.5)
    ax.plot([], [], color=GREY, lw=2.5, label="with content (systems independent)")
    ax.plot([], [], color=BLUE, lw=2.5, label="GP over systems")
    ax.plot([], [], "s", mfc="none", mec=INK, ms=6, label="my mean rating (50 items)")
    ax.set_xlabel("expected rating on my scale over 165 items, 0-100, with 95% interval")
    ax.set_xlim(0, 100)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Leaderboard: what a kernel over systems changes", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "gp_leaderboard.png")
    plt.close(fig)


def main() -> None:
    from fit_model import diagnostics

    d = load()
    jobs: list[Job] = [(c, (), FULL_SEED[c], DRAWS) for c in MODELS]
    jobs += [
        (c, (s,), 200 + 10 * i + LOSO_SEED[c], LOSO_DRAWS)
        for i, s in enumerate(RATED_SYSTEMS)
        for c in MODELS
    ]
    jobs += [
        (c, members, 300 + 10 * i + j, LOSO_DRAWS)
        for i, members in enumerate(GROUPS.values())
        for j, c in enumerate(MODELS)
    ]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        fits = list(pool.map(run, jobs))
    posts = {job[0]: f for job, f in zip(jobs, fits, strict=True) if not job[1]}
    held = {(job[0], job[1][0]): f for job, f in zip(jobs, fits, strict=True) if len(job[1]) == 1}
    group_of = {members: name for name, members in GROUPS.items()}
    grouped = {
        (job[0], group_of[job[1]]): f for job, f in zip(jobs, fits, strict=True) if len(job[1]) > 1
    }

    gp = posts["gp"]
    sweeps = CHAINS * (WARMUP + DRAWS)
    lines = [
        "# GP over systems: results",
        "",
        "Written by `scripts/fit_gp.py`; don't edit by hand. The model and its sampler",
        "are in `docs/gp.md`. 'with content' is the model of `docs/model.md`, fitted",
        "with the same seeds as in `results/model.md`, so its numbers are the same.",
        "",
        "## Sampler",
        "",
        f"{CHAINS} chains, {WARMUP} warm-up sweeps and {DRAWS} kept sweeps each; "
        f"{gp.seconds:.0f} s for {sweeps} sweeps, run alongside the other fits.",
        "",
        *diagnostics(gp),
        "",
        *kernel(posts),
        *leaderboard(posts, d),
        *loso(held, d),
        *group_loso(grouped, held, d),
    ]
    figure(posts, d)
    RESULTS.write_text("\n".join(lines))
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
