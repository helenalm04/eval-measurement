"""How the 50 rated items were picked.

I didn't pick them by hand. My harness drew them from the 67-item v1 benchmark with a
fixed seed:

1. up to 8 items at random from each bucket,
2. then 4 more at random from whatever was left, to get to 50.

Running that code again on v1 gives back exactly my 50 items, so I know how the sample
was drawn instead of having to assume it.

Inside a bucket every item is treated the same by both steps, so once you know how
many items a bucket ended up with (n_h), every set of that size was equally likely.
That means each bucket is a simple random sample and the usual stratified formulas
apply. Two buckets (structured_output with 8 items, summarisation with 6) were rated
completely, so they have no sampling error at all.

This only covers v1. The 98 items added in v3 didn't exist when the sample was drawn,
so they had no chance of being picked, and saying anything about them needs a model.
"""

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
    """Chance that an item in each bucket got rated, counting both steps.

    An item gets in if step 1 picks it, or step 1 misses it and the top-up picks it.
    The leftover pool is always the same size, so the top-up chance is a fixed number.
    """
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
