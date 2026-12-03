# Window statistics over a RunSeries (plan SEAM 3). Undefined statistics are None;
# nothing here raises on empty windows, zero arrivals or missing samples.
import statistics
from dataclasses import dataclass
from typing import List, Optional, Sequence

from trapdoor.classifier.config import ClassifierConfig
from trapdoor.series import RunSeries

# Absolute slack for float noise at window edges and in inclusive (>=) comparisons,
# so that e.g. 0.9 - 0.8 counts as a drop of at least 0.10.
EPS = 1e-9


@dataclass(frozen=True)
class WindowStats:
    start_s: float
    end_s: float
    median_ttft_s: Optional[float]             # None if no samples
    median_first_call_wait_s: Optional[float]  # None if no samples
    never_started_fraction: Optional[float]    # None if no arrivals
    hit_rate: Optional[float]                  # unweighted mean of defined per-bin rates
    arrivals_per_hour: float                   # means over the window's bins
    departures_per_hour: float
    goodput_per_hour: float
    degraded: bool


def at_least(value: Optional[float], bound: float) -> bool:
    """Inclusive comparison with float slack; an undefined value never qualifies."""
    return value is not None and value >= bound - EPS


def above(value: Optional[float], bound: float) -> bool:
    """Strict comparison; an undefined value never qualifies."""
    return value is not None and value > bound


def window_bins(series: RunSeries, start_s: float, end_s: float) -> List[int]:
    """Indices of bins lying entirely inside [start_s, end_s)."""
    return [
        i for i, t in enumerate(series.t)
        if t >= start_s - EPS and t + series.bin_s <= end_s + EPS
    ]


def median(samples: Sequence[float]) -> Optional[float]:
    """statistics.median of the samples, or None when there are none."""
    if not samples:
        return None
    return float(statistics.median(samples))


def hit_rate(series: RunSeries, start_s: float, end_s: float) -> Optional[float]:
    """Unweighted mean of the defined per-bin hit rates; None if none are defined."""
    values = [
        series.hit_rate[i] for i in window_bins(series, start_s, end_s)
        if series.hit_rate[i] is not None
    ]
    if not values:
        return None
    return sum(values) / len(values)


def metric_degraded(name: str, value: Optional[float], config: ClassifierConfig) -> bool:
    """Whether one window statistic meets its degraded criterion (SEAM 3 step 2)."""
    if name == 'median_ttft_s':
        return above(value, config.ttft_degraded_s)
    if name == 'median_first_call_wait_s':
        return above(value, config.first_call_wait_degraded_s)
    if name == 'never_started_fraction':
        return at_least(value, config.never_started_degraded_fraction)
    raise ValueError('unknown window metric %r' % (name,))


def degraded_criteria(stats: WindowStats, config: ClassifierConfig) -> List[str]:
    """Human-readable list of the degraded criteria the window meets (empty if none)."""
    out = []
    if metric_degraded('median_ttft_s', stats.median_ttft_s, config):
        out.append('median TTFT %.2f s > %g s' % (stats.median_ttft_s, config.ttft_degraded_s))
    if metric_degraded('median_first_call_wait_s', stats.median_first_call_wait_s, config):
        out.append('median first-call wait %.1f s > %g s'
                   % (stats.median_first_call_wait_s, config.first_call_wait_degraded_s))
    if metric_degraded('never_started_fraction', stats.never_started_fraction, config):
        out.append('never-started fraction %.3f >= %g'
                   % (stats.never_started_fraction, config.never_started_degraded_fraction))
    return out


def window_stats(series: RunSeries, start_s: float, end_s: float,
                 config: ClassifierConfig) -> WindowStats:
    """Statistics of the bins lying entirely inside [start_s, end_s)."""
    idx = window_bins(series, start_s, end_s)
    ttft = [x for i in idx for x in series.ttft_s[i]]
    waits = [x for i in idx for x in series.first_call_wait_s[i]]
    arrivals = sum(series.arrivals_per_hour[i] for i in idx)
    never = sum(series.never_started_per_hour[i] for i in idx)
    n = len(idx)

    def mean(field: str) -> float:
        values = getattr(series, field)
        return sum(values[i] for i in idx) / n if n else 0.0

    med_ttft = median(ttft)
    med_wait = median(waits)
    never_fraction = never / arrivals if arrivals > 0 else None
    degraded = (metric_degraded('median_ttft_s', med_ttft, config)
                or metric_degraded('median_first_call_wait_s', med_wait, config)
                or metric_degraded('never_started_fraction', never_fraction, config))
    return WindowStats(
        start_s=start_s,
        end_s=end_s,
        median_ttft_s=med_ttft,
        median_first_call_wait_s=med_wait,
        never_started_fraction=never_fraction,
        hit_rate=hit_rate(series, start_s, end_s),
        arrivals_per_hour=mean('arrivals_per_hour'),
        departures_per_hour=mean('departures_per_hour'),
        goodput_per_hour=mean('goodput_per_hour'),
        degraded=degraded,
    )
