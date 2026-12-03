# Window statistics over a RunSeries (plan SEAM 3). Each returns None when the
# statistic is undefined for the window instead of raising.
from typing import List, Optional

from trapdoor.series import RunSeries


def window_bins(series: RunSeries, start_s: float, end_s: float) -> List[int]:
    """Indices of bins lying entirely inside [start_s, end_s)."""
    return [
        i for i, t in enumerate(series.t)
        if t >= start_s and t + series.bin_s <= end_s
    ]


def sustain(series: RunSeries, start_s: float, end_s: float) -> Optional[float]:
    """Summed goodput / summed arrivals over the window; None if no bins or no arrivals."""
    idx = window_bins(series, start_s, end_s)
    if not idx:
        return None
    arrivals = sum(series.arrivals_per_hour[i] for i in idx)
    if not arrivals > 0:
        return None
    return sum(series.goodput_per_hour[i] for i in idx) / arrivals


def hit_rate(series: RunSeries, start_s: float, end_s: float) -> Optional[float]:
    """Unweighted mean of the defined per-bin hit rates; None if none are defined."""
    values = [
        series.hit_rate[i] for i in window_bins(series, start_s, end_s)
        if series.hit_rate[i] is not None
    ]
    if not values:
        return None
    return sum(values) / len(values)


def offered(series: RunSeries, start_s: float, end_s: float) -> Optional[float]:
    """Mean configured arrival rate (sessions/hour) over the window; None if no bins."""
    idx = window_bins(series, start_s, end_s)
    if not idx:
        return None
    return sum(series.offered_per_hour[i] for i in idx) / len(idx)
