# Simulator configuration. Frozen so a config fully identifies a run.
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple


def _is_multiple(value: float, step: float) -> bool:
    q = value / step
    return abs(q - round(q)) < 1e-9


@dataclass(frozen=True)
class SimConfig:
    seed: int = 0
    scenario: str = ''
    # Run length and reporting resolution.
    duration_s: float = 6000.0
    bin_s: float = 60.0
    # Session arrivals: Poisson, base rate, multiplied by surge_factor inside
    # [surge_start_s, surge_end_s) and by post_surge_factor from surge_end_s on.
    base_rate_per_s: float = 0.5
    surge_factor: float = 1.0
    surge_start_s: Optional[float] = None
    surge_end_s: Optional[float] = None
    post_surge_factor: float = 1.0
    # Sessions: turns drawn uniformly from [turns_min, turns_max]; call k sees a
    # prompt of initial_context_tokens + k * context_growth_tokens; consecutive
    # calls are separated by an exponential think/tool gap.
    turns_min: int = 16
    turns_max: int = 16
    initial_context_tokens: int = 4000
    context_growth_tokens: int = 2000
    gap_mean_s: float = 5.0
    # Server: num_slots parallel slots behind one FIFO call queue.
    num_slots: int = 16
    prefill_tokens_per_s: float = 9000.0
    decode_s: float = 0.8
    # Shared prefix cache.
    cache_capacity_tokens: float = 1800000.0
    # Goodput threshold.
    slowdown_limit: float = 4.0

    def __post_init__(self) -> None:
        def positive(name: str) -> None:
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ValueError('%s must be a positive finite number, got %r' % (name, value))

        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError('seed must be an int, got %r' % (self.seed,))
        for name in ('duration_s', 'bin_s', 'base_rate_per_s', 'surge_factor',
                     'post_surge_factor', 'gap_mean_s', 'prefill_tokens_per_s',
                     'cache_capacity_tokens', 'slowdown_limit'):
            positive(name)
        if not (isinstance(self.decode_s, (int, float)) and math.isfinite(self.decode_s)
                and self.decode_s >= 0):
            raise ValueError('decode_s must be a non-negative finite number')
        for name in ('turns_min', 'turns_max', 'num_slots'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError('%s must be an int >= 1, got %r' % (name, value))
        if self.turns_max < self.turns_min:
            raise ValueError('turns_max must be >= turns_min')
        for name in ('initial_context_tokens', 'context_growth_tokens'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError('%s must be a non-negative int, got %r' % (name, value))
        if self.initial_context_tokens + self.context_growth_tokens <= 0:
            raise ValueError('sessions need a positive context size')
        if not (self.decode_s > 0 or self.initial_context_tokens > 0):
            # Otherwise a one-call session has a 0-token prompt and no decode
            # time, so its ideal time is 0 and its slowdown is undefined.
            raise ValueError('decode_s or initial_context_tokens must be positive, '
                             'got decode_s=%r, initial_context_tokens=%r'
                             % (self.decode_s, self.initial_context_tokens))
        if not _is_multiple(self.duration_s, self.bin_s):
            raise ValueError('duration_s must be a multiple of bin_s')
        if (self.surge_start_s is None) != (self.surge_end_s is None):
            raise ValueError('surge_start_s and surge_end_s must both be set or both be None')
        if self.surge_start_s is not None:
            if not 0 <= self.surge_start_s < self.surge_end_s <= self.duration_s:
                raise ValueError('surge window must satisfy 0 <= start < end <= duration_s')
            for name in ('surge_start_s', 'surge_end_s'):
                if not _is_multiple(getattr(self, name), self.bin_s):
                    raise ValueError('%s must be a multiple of bin_s' % name)
        for _, _, rate in self.rate_segments():
            # base_rate_per_s * factor can underflow to 0 or overflow to inf even
            # when every field is a positive finite number.
            if not (math.isfinite(rate) and rate > 0):
                raise ValueError('base_rate_per_s * surge_factor and base_rate_per_s * '
                                 'post_surge_factor must be positive finite numbers, got %r'
                                 % (rate,))

    @property
    def has_surge(self) -> bool:
        return self.surge_start_s is not None

    @property
    def n_bins(self) -> int:
        return int(round(self.duration_s / self.bin_s))

    def rate_segments(self) -> List[Tuple[float, float, float]]:
        """Piecewise-constant arrival schedule as (start, end, rate_per_s), covering [0, duration_s)."""
        end = float(self.duration_s)
        if not self.has_surge:
            return [(0.0, end, self.base_rate_per_s)]
        a, b = float(self.surge_start_s), float(self.surge_end_s)
        segments = [
            (0.0, a, self.base_rate_per_s),
            (a, b, self.base_rate_per_s * self.surge_factor),
            (b, end, self.base_rate_per_s * self.post_surge_factor),
        ]
        return [s for s in segments if s[1] > s[0]]

    def rate_at(self, time: float) -> float:
        for start, stop, rate in self.rate_segments():
            if start <= time < stop:
                return rate
        return 0.0

    def mean_rate(self, a: float, b: float) -> float:
        """Configured arrival rate (per second) averaged over [a, b)."""
        if not b > a:
            raise ValueError('need b > a')
        total = 0.0
        for start, stop, rate in self.rate_segments():
            if start <= a and b <= stop:
                return rate  # exact, no rounding from re-averaging
            overlap = min(b, stop) - max(a, start)
            if overlap > 0:
                total += overlap * rate
        return total / (b - a)
