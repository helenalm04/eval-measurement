from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# parents[2] is the repo root, so this works wherever the code is run from.
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "catalan.csv"

SCORERS = (
    "language",
    "lexical_purity",
    "lexicon",
    "agreement",
    "complete",
    "no_loop",
    "constraints",
    "contains_answer",
    "chrf",
    "json_valid",
    "non_empty",
)

# The systems I rated, weakest to strongest by my ratings. I rated gpt-oss-20b later,
# after predicting its score, so its ratings live in their own file.
RATED_SYSTEMS = (
    "base05-zeroshot",
    "sft05-all",
    "base-fewshot",
    "sala-mixed",
    "salamandra-2b",
    "gpt-oss-20b",
    "gpt-oss-120b",
)


# What each system is, for the kernel over systems in docs/gp.md: its model family and
# its size in billions of parameters. Fine-tunes and few-shot prompts of one base model
# share both. gpt-oss is mixture-of-experts and this is its total size, not the part
# that is active per token. I count qwen3.8-27b as its own family: it's a newer
# generation than Qwen2.5, trained on different data.
SYSTEM_INFO: dict[str, tuple[str, float]] = {
    "base05-zeroshot": ("qwen2.5", 0.5),
    "sft05-600": ("qwen2.5", 0.5),
    "sft05-long": ("qwen2.5", 0.5),
    "sft05-3ep": ("qwen2.5", 0.5),
    "sft05-all": ("qwen2.5", 0.5),
    "base-zeroshot": ("qwen2.5", 1.5),
    "base-fewshot": ("qwen2.5", 1.5),
    "sft-600": ("qwen2.5", 1.5),
    "qwen3b-base": ("qwen2.5", 3.0),
    "qwen7b-base": ("qwen2.5", 7.0),
    "qwen14b-base": ("qwen2.5", 14.0),
    "salamandra-2b": ("salamandra", 2.0),
    "sala-fewshot": ("salamandra", 2.0),
    "sala-mixed": ("salamandra", 2.0),
    "sala-constraints": ("salamandra", 2.0),
    "salamandra-7b": ("salamandra", 7.0),
    "gpt-oss-20b": ("gpt-oss", 21.0),
    "gpt-oss-120b": ("gpt-oss", 117.0),
    "qwen3.8-27b": ("qwen3.8", 27.0),
}


def rating_to_100(rating: NDArray[np.float64]) -> NDArray[np.float64]:
    """Put a 1-5 rating on the harness's 0-100 scale: 1 is 0, 5 is 100."""
    return (rating - 1.0) / 4.0 * 100.0


@dataclass(frozen=True)
class Responses:
    """The table stored column by column. Missing values are NaN."""

    systems: tuple[str, ...]
    items: tuple[str, ...]
    scorers: tuple[str, ...]
    system_idx: NDArray[np.int64]
    item_idx: NDArray[np.int64]
    bucket: NDArray[np.str_]
    in_v1: NDArray[np.bool_]
    human: NDArray[np.float64]
    harness: NDArray[np.float64]
    harness_ungated: NDArray[np.float64]
    scores: NDArray[np.float64]

    @property
    def n(self) -> int:
        """Number of rows."""
        return len(self.system_idx)

    @property
    def rated(self) -> NDArray[np.bool_]:
        """Rows I gave a rating to."""
        return ~np.isnan(self.human)

    def system_mask(self, system: str) -> NDArray[np.bool_]:
        """Rows belonging to one system."""
        # mypy can't tell that == on an array gives a bool array, so I name the type here.
        mask: NDArray[np.bool_] = self.system_idx == self.systems.index(system)
        return mask

    def item_bucket(self) -> dict[str, str]:
        """Each item's bucket, keyed by item name."""
        return {self.items[i]: str(b) for i, b in zip(self.item_idx, self.bucket, strict=True)}

    def subset(self, mask: NDArray[np.bool_]) -> Responses:
        """Rows where mask holds. Keeps the full system and item lists, so codes stay valid."""
        return Responses(
            systems=self.systems,
            items=self.items,
            scorers=self.scorers,
            system_idx=self.system_idx[mask],
            item_idx=self.item_idx[mask],
            bucket=self.bucket[mask],
            in_v1=self.in_v1[mask],
            human=self.human[mask],
            harness=self.harness[mask],
            harness_ungated=self.harness_ungated[mask],
            scores=self.scores[mask],
        )


def _float(cell: str) -> float:
    # An empty cell means the scorer abstained, or that I didn't rate this row.
    return float(cell) if cell != "" else np.nan


def _later_ratings(folder: Path) -> dict[tuple[str, str], float]:
    """Ratings from data/ratings_<system>.json files, keyed by (system, item)."""
    out = {}
    for f in sorted(folder.glob("ratings_*.json")):
        r = json.loads(f.read_text())
        out.update({(r["system"], item): float(v) for item, v in r["final"].items()})
    return out


def _rating(row: dict[str, str], extra: dict[tuple[str, str], float]) -> float:
    return extra.get((row["system"], row["item"]), _float(row["human"]))


def load(path: str | Path = DEFAULT_PATH) -> Responses:
    """Read the CSV into a Responses."""
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} is empty")

    extra = _later_ratings(Path(path).parent)

    # Sorting means a system or item gets the same code every time I load the file.
    systems = tuple(sorted({r["system"] for r in rows}))
    items = tuple(sorted({r["item"] for r in rows}))
    s_code = {s: k for k, s in enumerate(systems)}
    i_code = {s: k for k, s in enumerate(items)}

    return Responses(
        systems=systems,
        items=items,
        scorers=SCORERS,
        system_idx=np.array([s_code[r["system"]] for r in rows], dtype=np.int64),
        item_idx=np.array([i_code[r["item"]] for r in rows], dtype=np.int64),
        bucket=np.array([r["bucket"] for r in rows], dtype=np.str_),
        in_v1=np.array([r["in_v1"] == "1" for r in rows], dtype=np.bool_),
        human=np.array([_rating(r, extra) for r in rows], dtype=np.float64),
        harness=np.array([float(r["harness"]) for r in rows], dtype=np.float64),
        harness_ungated=np.array([float(r["harness_ungated"]) for r in rows], dtype=np.float64),
        scores=np.array([[_float(r[s]) for s in SCORERS] for r in rows], dtype=np.float64),
    )
