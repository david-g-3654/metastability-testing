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
    'goodput_per_hour',
    'hit_rate',
    'working_set_tokens',
)


@dataclass(frozen=True)
class RunSeries:
    # Bin i covers [t[i], t[i] + bin_s) seconds from run start, with t[i] == i * bin_s.
    # Every per-bin field is a tuple with one entry per bin.
    bin_s: float
    t: Tuple[float, ...]
    # Configured session arrival rate averaged over the bin, in sessions/hour.
    offered_per_hour: Tuple[float, ...]
    # Sessions that actually arrived in the bin, scaled to sessions/hour.
    arrivals_per_hour: Tuple[float, ...]
    # Sessions that completed in the bin with slowdown <= slowdown_limit, scaled to sessions/hour.
    goodput_per_hour: Tuple[float, ...]
    # Cached prompt tokens / prompt tokens over calls whose service started in the
    # bin; None when no prompt tokens were served in the bin.
    hit_rate: Tuple[Optional[float], ...]
    # Working set W = N * c_mean: summed context tokens of live sessions at bin end.
    working_set_tokens: Tuple[float, ...]
    cache_capacity_tokens: float
    # Surge window [surge_start_s, surge_end_s); both None when the run has no surge.
    surge_start_s: Optional[float] = None
    surge_end_s: Optional[float] = None
    slowdown_limit: float = 4.0
    scenario: str = ''
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        n = len(self.t)
        if n == 0:
            raise ValueError('RunSeries needs at least one bin')
        if not self.bin_s > 0:
            raise ValueError('bin_s must be positive')
        for name in _PER_BIN_FIELDS:
            if len(getattr(self, name)) != n:
                raise ValueError('%s must have one entry per bin' % name)
        if (self.surge_start_s is None) != (self.surge_end_s is None):
            raise ValueError('surge_start_s and surge_end_s must both be set or both be None')
        if self.surge_start_s is not None and not 0 <= self.surge_start_s < self.surge_end_s:
            raise ValueError('surge window must satisfy 0 <= start < end')

    @property
    def duration_s(self) -> float:
        return len(self.t) * self.bin_s
