"""Demand reduction on marginal units for uniform price auctions.

Applied per fleet and station to the unit bids of any bidding strategy. With the
fleet's n unit bids ranked B_(1) >= ... >= B_(n) and m = ceil(n / 2):

    b_(j) = B_(j)                                       j <= m   (inframarginal)
    b_(j) = B_(j) * (1 - (1 / I) * (j - m) / (n - m))   j >  m   (marginal)

I >= 2 is the number of fleets in the market. The highest bid is never cut, a
single bid stays unchanged, no bid is cut by more than 1/I <= 50 %, the order is
preserved and equal bids share the rank of the first of them.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from simulation.helper.types import RegionId

Bids = dict["RegionId", list[tuple[int, float, int]]]


def shade_marginal(prices: Sequence[float], n_fleets: int) -> list[float]:
    """Apply the rank rule to one fleet's unit bids at one station; output in input order."""
    n = len(prices)
    if n < 2:
        return list(prices)
    m = math.ceil(n / 2)
    max_cut = 1.0 / max(n_fleets, 2)
    out = list(prices)
    rank, previous = 0, None
    for position, i in enumerate(sorted(range(n), key=lambda k: -prices[k]), 1):
        if prices[i] != previous:  # equal bids keep the rank of the first of them
            rank, previous = position, prices[i]
        if rank > m:
            out[i] = prices[i] * (1.0 - max_cut * (rank - m) / (n - m))
    return out


def reduce_evaluations(evaluations: list[dict], n_fleets: int) -> None:
    """Shade per-vehicle bids {"cs", "bid", ...} in place, grouped by station.

    Keeps the original bid in "bid_raw" and marks shaded bids with "reduced".
    """
    by_station: dict[RegionId, list[dict]] = defaultdict(list)
    for ev in evaluations:
        by_station[ev["cs"]].append(ev)
    for group in by_station.values():
        shaded = shade_marginal([ev["bid"] for ev in group], n_fleets)
        for ev, bid in zip(group, shaded, strict=True):
            ev["bid_raw"], ev["reduced"], ev["bid"] = ev["bid"], bid < ev["bid"], bid