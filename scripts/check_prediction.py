"""Compare my gpt-oss-20b ratings with the predictions I committed before rating it.

Writes results/prediction_check.md."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RATINGS = ROOT / "data" / "ratings_gpt-oss-20b.json"
RESULTS = ROOT / "results" / "prediction_check.md"

# Copied from results/predictions.md, committed in 4ffaa2d before any rating.
PREDICTED = {
    "harness": (79.4, None),
    "isotonic": (43.7, None),
    "ridge": (49.6, None),
    "model, one factor": (49.4, (39.0, 60.5)),
    "model, with content": (57.4, (19.5, 89.5)),
}


def to_100(ratings: dict[str, int]) -> float:
    return (sum(ratings.values()) / len(ratings) - 1) / 4 * 100


def main() -> None:
    r = json.loads(RATINGS.read_text())
    truth = to_100(r["final"])
    first = to_100(r["first"])
    changed = sum(r["first"][k] != r["final"][k] for k in r["final"])

    lines = [
        "# Checking the predictions for gpt-oss-20b",
        "",
        "I committed the predictions in `results/predictions.md` (commit 4ffaa2d) and only",
        "then rated gpt-oss-20b on the same 50 items as the other six systems.",
        "",
        f"My mean rating: **{truth:.1f}** on the 0-100 scale ({len(r['final'])} items).",
        f"Before changing {changed} ratings on a second look it was {first:.1f}.",
        "",
        "| method | predicted | error | 95% interval | contains my rating |",
        "|---|---|---|---|---|",
    ]
    for name, (pred, ci) in PREDICTED.items():
        if ci is None:
            cells = "-", "-"
        else:
            cells = f"[{ci[0]:.1f}, {ci[1]:.1f}]", "yes" if ci[0] <= truth <= ci[1] else "no"
        lines.append(f"| {name} | {pred:.1f} | {pred - truth:+.1f} | {cells[0]} | {cells[1]} |")
    lines.append("")
    RESULTS.write_text("\n".join(lines))
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
