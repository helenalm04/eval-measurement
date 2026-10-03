"""Load the response table that every analysis here works from.

A row is one system's answer to one benchmark item. It carries the value of every
automatic scorer, the harness score built from them, and my 1-5 rating if I gave one.
See data/README.md for where the numbers come from.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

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

# The six systems I rated, weakest to strongest by my ratings.
RATED_SYSTEMS = (
    "base05-zeroshot",
    "sft05-all",
    "base-fewshot",
    "sala-mixed",
    "salamandra-2b",
    "gpt-oss-120b",
)


def rating_to_100(rating: NDArray[np.float64]) -> NDArray[np.float64]:
    """Put a 1-5 rating on the harness's 0-100 scale: 1 is 0, 5 is 100."""
    return (rating - 1.0) / 4.0 * 100.0


@dataclass(frozen=True)
class Responses:
    """Columnar view of the table. Missing values are NaN throughout.

    `system_idx` and `item_idx` index into `systems` and `items`, so a model can use
    them directly as integer codes.
    """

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
        return len(self.system_idx)

    @property
    def rated(self) -> NDArray[np.bool_]:
        return ~np.isnan(self.human)

    def system_mask(self, system: str) -> NDArray[np.bool_]:
        mask: NDArray[np.bool_] = self.system_idx == self.systems.index(system)
        return mask

    def item_bucket(self) -> dict[str, str]:
        """Each item's bucket."""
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
    return float(cell) if cell != "" else np.nan


def load(path: str | Path = DEFAULT_PATH) -> Responses:
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} is empty")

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
        human=np.array([_float(r["human"]) for r in rows], dtype=np.float64),
        harness=np.array([float(r["harness"]) for r in rows], dtype=np.float64),
        harness_ungated=np.array([float(r["harness_ungated"]) for r in rows], dtype=np.float64),
        scores=np.array([[_float(r[s]) for s in SCORERS] for r in rows], dtype=np.float64),
    )
