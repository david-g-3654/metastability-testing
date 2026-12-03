# Seam between run producers (the simulator now, a real harness later) and the
# trap classifier. Stdlib only. Pinned by the plan: do not change it unilaterally.
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class Label(str, Enum):
    HEALTHY = 'healthy'
    RECOVERING = 'recovering'
    OVERLOADED = 'overloaded'
    TRAPPED = 'trapped'


_PER_BIN_FIELDS = (
    'offered_per_hour',
    'arrivals_per_hour',
    'never_started_per_hour',
    'departures_per_hour',
    'goodput_per_hour',
    'removed_per_hour',
    'hit_rate',
    'ttft_s',
    'first_call_wait_s',
    'working_set_tokens',
)
_COHORT_FIELDS = ('departures_by_arrival_per_hour', 'goodput_by_arrival_per_hour')


@dataclass(frozen=True)
class RunSeries:
    # Bin i covers [t[i], t[i] + bin_s) seconds from run start, with t[i] == i * bin_s.
    # Every per-bin field is a tuple with one entry per bin. '*_per_hour' fields are
    # counts in the bin scaled by 3600 / bin_s.
    bin_s: float
    t: Tuple[float, ...]
    # Configured session arrival rate averaged over the bin (the schedule, not a count).
    offered_per_hour: Tuple[float, ...]
    # Sessions that arrived in the bin.
    arrivals_per_hour: Tuple[float, ...]
    # Of the sessions that arrived in the bin, those whose first call never started
    # service: still waiting at run end, or removed before starting.
    never_started_per_hour: Tuple[float, ...]
    # Sessions that completed in the bin, good or not. Removed sessions are not departures.
    departures_per_hour: Tuple[float, ...]
    # Sessions that completed in the bin with slowdown <= slowdown_limit AND at least
    # itl_ok_fraction_min of their decode steps at an inter-token latency <= itl_slo_s.
    # Slowdown = (completion - arrival, so including first-call wait) / unloaded reference.
    goodput_per_hour: Tuple[float, ...]
    # Sessions removed (killed) in the bin by an intervention.
    removed_per_hour: Tuple[float, ...]
    # Cached prompt tokens / prompt tokens over calls whose service started in the
    # bin (a shared prefix counts as cached); None when no call started in the bin.
    hit_rate: Tuple[Optional[float], ...]
    # TTFT samples in seconds, one per call whose first token was produced in the
    # bin: call submission -> first token (queue wait + prefill + first decode step).
    ttft_s: Tuple[Tuple[float, ...], ...]
    # First-call wait samples in seconds, one per session whose first call started
    # service in the bin: session arrival -> start of service of its first call.
    first_call_wait_s: Tuple[Tuple[float, ...], ...]
    # Working set W = N * c_mean: summed context tokens of live sessions at bin end.
    working_set_tokens: Tuple[float, ...]
    cache_capacity_tokens: float
    # Surge window [surge_start_s, surge_end_s); surge_start_s is the trigger.
    # Both None when the run has no surge.
    surge_start_s: Optional[float] = None
    surge_end_s: Optional[float] = None
    slowdown_limit: float = 4.0
    itl_slo_s: float = 0.05
    itl_ok_fraction_min: float = 0.95
    # Reference overload rate (lambda_ref) in sessions/hour; None when unknown.
    reference_rate_per_hour: Optional[float] = None
    # Time at which sessions that arrived during the surge were removed; None if never.
    kill_surge_sessions_at_s: Optional[float] = None
    scenario: str = ''
    seed: Optional[int] = None
    # Arrival cohorts, the paper's goodput measure (section 3.2): of the sessions that
    # arrived in the bin, those that completed by run end, and those of them that
    # met both goodput SLOs. Sessions still live at run end, or removed, count in
    # neither. Optional: None when the producer does not record cohorts.
    departures_by_arrival_per_hour: Optional[Tuple[float, ...]] = None
    goodput_by_arrival_per_hour: Optional[Tuple[float, ...]] = None

    def __post_init__(self) -> None:
        n = len(self.t)
        if n == 0:
            raise ValueError('RunSeries needs at least one bin')
        if not self.bin_s > 0:
            raise ValueError('bin_s must be positive')
        for name in _PER_BIN_FIELDS:
            if len(getattr(self, name)) != n:
                raise ValueError('%s must have one entry per bin' % name)
        for name in _COHORT_FIELDS:
            value = getattr(self, name)
            if value is not None and len(value) != n:
                raise ValueError('%s must have one entry per bin when set' % name)
        for name in ('ttft_s', 'first_call_wait_s'):
            if not all(isinstance(samples, tuple) for samples in getattr(self, name)):
                raise ValueError('%s must hold one tuple of samples per bin' % name)
        if (self.surge_start_s is None) != (self.surge_end_s is None):
            raise ValueError('surge_start_s and surge_end_s must both be set or both be None')
        if self.surge_start_s is not None and not 0 <= self.surge_start_s < self.surge_end_s:
            raise ValueError('surge window must satisfy 0 <= start < end')
        if self.reference_rate_per_hour is not None and not self.reference_rate_per_hour > 0:
            raise ValueError('reference_rate_per_hour must be positive when set')
        if self.kill_surge_sessions_at_s is not None:
            if self.surge_end_s is None or self.kill_surge_sessions_at_s < self.surge_end_s:
                raise ValueError('kill_surge_sessions_at_s needs a surge and must not precede surge_end_s')

    @property
    def duration_s(self) -> float:
        return len(self.t) * self.bin_s



def _whole_bin_count(series: RunSeries, values: Tuple[float, ...], start_s: float,
                     end_s: float) -> float:
    scale = series.bin_s / 3600.0
    return sum(v * scale for t, v in zip(series.t, values)
               if t >= start_s and t + series.bin_s <= end_s)


def cohort_goodput(series: RunSeries, start_s: float, end_s: float) -> float:
    """Sessions that arrived in [start_s, end_s) and completed good by run end.

    A count, not a rate. Compare it with the same cohort of a no-surge control
    run, as the paper does (section 3.2): the run must last long enough for the
    cohort to finish, since a session still live at run end does not count.
    Only bins that lie wholly inside [start_s, end_s) are counted.
    """
    if series.goodput_by_arrival_per_hour is None:
        raise ValueError('series has no arrival-cohort goodput')
    if not end_s > start_s:
        raise ValueError('need end_s > start_s')
    return _whole_bin_count(series, series.goodput_by_arrival_per_hour, start_s, end_s)


def cohort_counts(series: RunSeries, start_s: float, end_s: float) -> dict:
    """Arrivals, completions and good completions of the sessions arriving in [start_s, end_s).

    Counts, over whole bins only; see cohort_goodput.
    """
    if series.goodput_by_arrival_per_hour is None or series.departures_by_arrival_per_hour is None:
        raise ValueError('series has no arrival-cohort goodput')
    if not end_s > start_s:
        raise ValueError('need end_s > start_s')
    return {
        'arrivals': _whole_bin_count(series, series.arrivals_per_hour, start_s, end_s),
        'completed': _whole_bin_count(series, series.departures_by_arrival_per_hour,
                                      start_s, end_s),
        'good': _whole_bin_count(series, series.goodput_by_arrival_per_hour, start_s, end_s),
    }
