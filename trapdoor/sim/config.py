# Simulator configuration. Frozen so a config fully identifies a run.
# docs/simulator.md describes every field and which values are our assumptions.
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple


def _is_multiple(value: float, step: float) -> bool:
    q = value / step
    return abs(q - round(q)) < 1e-9


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class SimConfig:
    seed: int = 0
    scenario: str = ''
    # Run length and reporting resolution.
    duration_s: float = 6000.0
    bin_s: float = 60.0
    # Session arrivals: Poisson, base rate, multiplied by surge_factor inside
    # [surge_start_s, surge_end_s) and by post_surge_factor from surge_end_s on.
    base_rate_per_s: float = 0.115
    surge_factor: float = 1.0
    surge_start_s: Optional[float] = None
    surge_end_s: Optional[float] = None
    post_surge_factor: float = 1.0
    # lambda_ref: the warm-cache critical session rate, reported, not used by the model.
    reference_rate_per_s: Optional[float] = None
    # Control (a): remove every live session that arrived in the surge window.
    kill_surge_sessions_at_s: Optional[float] = None
    # Sessions: turns drawn uniformly from [turns_min, turns_max]. Every call
    # sees the shared prefix plus a private context of
    # initial_context_tokens + k * context_growth_tokens for call k (from 0).
    # Consecutive calls are separated by an exponential think/tool gap.
    turns_min: int = 10
    turns_max: int = 50
    shared_prefix_tokens: int = 24000
    initial_context_tokens: int = 8000
    context_growth_tokens: int = 4000
    output_tokens: int = 50
    gap_mean_s: float = 30.0
    # Server: num_slots parallel slots behind one FIFO call queue. A call
    # prefills its uncached prompt tokens at prefill_tokens_per_s, then decodes
    # output_tokens at an inter-token latency fixed when the call starts:
    # itl_idle_s + (itl_full_s - itl_idle_s) * (busy / num_slots) ** itl_power.
    num_slots: int = 32
    prefill_tokens_per_s: float = 3500.0
    itl_idle_s: float = 0.02
    itl_full_s: float = 0.14
    itl_power: float = 3.0
    # Prefix cache: the shared prefix stays resident; private suffixes are
    # evicted tail-first, cache_block_tokens at a time, least recently used first.
    cache_capacity_tokens: float = 1.2e7
    cache_block_tokens: int = 256
    # Goodput thresholds.
    slowdown_limit: float = 4.0
    itl_slo_s: float = 0.05
    itl_ok_fraction_min: float = 0.95

    def __post_init__(self) -> None:
        def positive(name: str) -> None:
            value = getattr(self, name)
            if not (_is_number(value) and math.isfinite(value) and value > 0):
                raise ValueError('%s must be a positive finite number, got %r' % (name, value))

        def count(name: str, minimum: int) -> None:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError('%s must be an int >= %d, got %r' % (name, minimum, value))

        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError('seed must be an int, got %r' % (self.seed,))
        for name in ('duration_s', 'bin_s', 'base_rate_per_s', 'surge_factor',
                     'post_surge_factor', 'gap_mean_s', 'prefill_tokens_per_s',
                     'itl_idle_s', 'itl_full_s', 'itl_power', 'cache_capacity_tokens',
                     'slowdown_limit', 'itl_slo_s'):
            positive(name)
        if self.itl_full_s < self.itl_idle_s:
            raise ValueError('itl_full_s must be >= itl_idle_s')
        if not (_is_number(self.itl_ok_fraction_min)
                and 0.0 <= self.itl_ok_fraction_min <= 1.0):
            raise ValueError('itl_ok_fraction_min must be in [0, 1], got %r'
                             % (self.itl_ok_fraction_min,))
        for name in ('turns_min', 'turns_max', 'num_slots', 'output_tokens', 'cache_block_tokens'):
            count(name, 1)
        for name in ('shared_prefix_tokens', 'initial_context_tokens', 'context_growth_tokens'):
            count(name, 0)
        if self.turns_max < self.turns_min:
            raise ValueError('turns_max must be >= turns_min')
        # output_tokens >= 1 and itl_idle_s > 0 make every call, and so every
        # session's unloaded reference time, positive: slowdown is always defined.
        if not self.shared_prefix_tokens < self.cache_capacity_tokens:
            raise ValueError('shared_prefix_tokens must be smaller than cache_capacity_tokens')
        if not _is_multiple(self.duration_s, self.bin_s):
            raise ValueError('duration_s must be a multiple of bin_s')
        if (self.surge_start_s is None) != (self.surge_end_s is None):
            raise ValueError('surge_start_s and surge_end_s must both be set or both be None')
        if self.surge_start_s is not None:
            for name in ('surge_start_s', 'surge_end_s'):
                value = getattr(self, name)
                if not (_is_number(value) and math.isfinite(value)):
                    raise ValueError('%s must be a finite number, got %r' % (name, value))
            if not 0 <= self.surge_start_s < self.surge_end_s <= self.duration_s:
                raise ValueError('surge window must satisfy 0 <= start < end <= duration_s')
            for name in ('surge_start_s', 'surge_end_s'):
                if not _is_multiple(getattr(self, name), self.bin_s):
                    raise ValueError('%s must be a multiple of bin_s' % name)
        if self.reference_rate_per_s is not None:
            positive('reference_rate_per_s')
        if self.kill_surge_sessions_at_s is not None:
            value = self.kill_surge_sessions_at_s
            if not (_is_number(value) and math.isfinite(value)):
                raise ValueError('kill_surge_sessions_at_s must be a finite number, got %r'
                                 % (value,))
            if not self.has_surge:
                raise ValueError('kill_surge_sessions_at_s needs a surge')
            if not self.surge_end_s <= value < self.duration_s:
                raise ValueError('kill_surge_sessions_at_s must satisfy '
                                 'surge_end_s <= value < duration_s, got %r' % (value,))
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

    def itl_s(self, busy: float) -> float:
        """Inter-token latency with `busy` calls decoding (the call itself included).

        The model passes whole counts; warm_saturation_itl_s passes a mean, which
        need not be a whole number.
        """
        frac = min(max(busy, 0), self.num_slots) / float(self.num_slots)
        return self.itl_idle_s + (self.itl_full_s - self.itl_idle_s) * frac ** self.itl_power

    def warm_session_work_s(self, itl: float) -> float:
        """Slot-seconds of a mean session whose every call finds its previous prompt cached."""
        mean_turns = (self.turns_min + self.turns_max) / 2.0
        prefill = (self.initial_context_tokens
                   + (mean_turns - 1) * self.context_growth_tokens) / self.prefill_tokens_per_s
        return prefill + mean_turns * self.output_tokens * itl

    def warm_saturation_itl_s(self) -> float:
        """ITL when a warm cache keeps every slot busy.

        Only decoding calls set the ITL, and in a saturated warm system the share
        of slots decoding equals decode time / total slot time of a mean session.
        That share depends on the ITL itself, so solve for the fixed point. The
        mean number of decoding calls is not a whole number, so it is not rounded:
        rounding moved lambda_ref by about 7 %.
        """
        mean_turns = (self.turns_min + self.turns_max) / 2.0
        prefill = self.warm_session_work_s(0.0)

        def excess(itl: float) -> float:
            decode = mean_turns * self.output_tokens * itl
            return self.itl_s(self.num_slots * decode / (prefill + decode)) - itl

        # itl_s stays within [itl_idle_s, itl_full_s], so excess(itl_idle_s) >= 0
        # and excess(itl_full_s) <= 0: a root lies between them, and bisection
        # finds one. For the defaults the root is unique; a steep itl_power
        # could give several, and bisection then returns one of them.
        lo, hi = self.itl_idle_s, self.itl_full_s
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if excess(mid) > 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def warm_critical_rate_per_s(self) -> float:
        """lambda_ref: session rate at which a warm cache keeps every slot busy."""
        return self.num_slots / self.warm_session_work_s(self.warm_saturation_itl_s())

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
