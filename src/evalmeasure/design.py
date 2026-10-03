"""How the 50 rated items were sampled, and the bucket sizes that follow from it.

The items are a seeded random sample from the 67 v1 items: up to 8 per bucket, then 4
more from what was left. data/README.md explains why this matters."""

from __future__ import annotations

from dataclasses import dataclass

from evalmeasure.data import RATED_SYSTEMS, Responses

# The two numbers from the sampling code: step 1 and step 2 above.
PER_BUCKET = 8
TOP_UP = 4


@dataclass(frozen=True)
class Stratum:
    """One bucket of v1: how many items it has and how many I rated."""

    bucket: str
    population: int  # N_h, items in this bucket in v1
    sampled: int  # n_h, items I rated

    @property
    def fpc(self) -> float:
        """Finite-population correction, 1 - n_h/N_h. Zero when I rated the whole bucket."""
        return 1.0 - self.sampled / self.population


def strata(data: Responses) -> list[Stratum]:
    """N_h and n_h for each bucket, counted from the table."""
    # Every item appears once per system, so I count over one system's rows. It has
    # to be one I rated, otherwise n_h would come out as zero.
    one_system = data.system_mask(RATED_SYSTEMS[0])
    out = []
    for b in sorted(set(data.bucket[one_system].tolist())):
        in_b = one_system & (data.bucket == b)
        out.append(
            Stratum(
                bucket=b,
                population=int((in_b & data.in_v1).sum()),
                sampled=int((in_b & data.rated).sum()),
            )
        )
    return out


def inclusion_probabilities(population: dict[str, int]) -> dict[str, float]:
    """Chance that an item in each bucket got rated, counting both sampling steps."""
    first = {b: min(PER_BUCKET, n) / n for b, n in population.items()}
    leftover = sum(n - min(PER_BUCKET, n) for n in population.values())
    top = TOP_UP / leftover if leftover else 0.0
    return {b: first[b] + (1 - first[b]) * top for b in population}


def check_rated_items_are_v1(data: Responses) -> None:
    """All rated items should be in v1, otherwise the design above is wrong."""
    bad = data.rated & ~data.in_v1
    if bad.any():
        items = sorted({data.items[i] for i in data.item_idx[bad]})
        raise ValueError(f"rated items outside v1: {items}")
