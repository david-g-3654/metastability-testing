# The arrival schedule of one real-engine run, and its inference-perf form.
# Stdlib only. The schedule is the surge-by-load protocol (paper section 5.2)
# the simulator runs, with every rate rescaled to the engine's measured
# lambda_ref, so a cell of the simulated surge map and a real run share one
# definition.
import json
import math
from dataclasses import dataclass
from typing import Optional, Tuple

Segment = Tuple[float, float, float]  # (start_s, end_s, rate_per_s)


@dataclass(frozen=True)
class Protocol:
    # lambda_ref of the engine under test, sessions/second, measured on it.
    reference_rate_per_s: float
    # Piecewise-constant session arrival rate covering [0, duration_s), in order.
    segments: Tuple[Segment, ...]
    surge_start_s: Optional[float] = None
    surge_end_s: Optional[float] = None
    scenario: str = ''
    seed: int = 0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.reference_rate_per_s) and self.reference_rate_per_s > 0):
            raise ValueError('reference_rate_per_s must be positive, got %r' % (self.reference_rate_per_s,))
        if not self.segments:
            raise ValueError('a protocol needs at least one segment')
        expected_start = 0.0
        for start, end, rate in self.segments:
            if start != expected_start or not end > start:
                raise ValueError('segments must be contiguous from 0 and non-empty, got %r' % (self.segments,))
            if not (math.isfinite(rate) and rate >= 0):
                raise ValueError('segment rates must be finite and non-negative, got %r' % (rate,))
            expected_start = end
        if (self.surge_start_s is None) != (self.surge_end_s is None):
            raise ValueError('surge_start_s and surge_end_s must both be set or both be None')

    @property
    def duration_s(self) -> float:
        return self.segments[-1][1]

    def mean_rate(self, a: float, b: float) -> float:
        """Scheduled arrival rate (per second) averaged over [a, b)."""
        if not b > a:
            raise ValueError('need b > a')
        total = 0.0
        for start, end, rate in self.segments:
            overlap = min(b, end) - max(a, start)
            if overlap > 0:
                total += overlap * rate
        return total / (b - a)

    def rate_expression(self) -> str:
        """The schedule as an inference-perf session_rate expression over stage time t.

        Every segment but the last ends with a `t < end` branch; the last takes
        the rest of the stage. Rates are written with 12 significant digits.
        """
        branches = ['(%.12g, t < %.12g)' % (rate, end) for _, end, rate in self.segments[:-1]]
        branches.append('(%.12g, True)' % self.segments[-1][2])
        return 'Piecewise(%s)' % ', '.join(branches)

    def expected_sessions(self) -> float:
        return sum((end - start) * rate for start, end, rate in self.segments)

    def to_dict(self) -> dict:
        return {
            'reference_rate_per_s': self.reference_rate_per_s,
            'segments': [list(s) for s in self.segments],
            'surge_start_s': self.surge_start_s,
            'surge_end_s': self.surge_end_s,
            'scenario': self.scenario,
            'seed': self.seed,
            'session_rate': self.rate_expression(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'Protocol':
        return cls(
            reference_rate_per_s=float(data['reference_rate_per_s']),
            segments=tuple((float(a), float(b), float(r)) for a, b, r in data['segments']),
            surge_start_s=data.get('surge_start_s'),
            surge_end_s=data.get('surge_end_s'),
            scenario=str(data.get('scenario', '')),
            seed=int(data.get('seed', 0)),
        )

    def dumps(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def surge_protocol(reference_rate_per_s: float, surge_size: float, post_fraction: float,
                   seed: int = 0, control: bool = False) -> Protocol:
    """One cell of the surge-by-load map, for an engine whose lambda_ref is given.

    The schedule is the simulator's (trapdoor.sim.surge_by_load): a 30-minute
    warm-up and a ten-minute surge at minutes 15-25 of a two-hour run, base
    rate 0.5 lambda_ref, post-surge rate post_fraction * lambda_ref. Only the
    rates change, scaled from the simulator's lambda_ref to the engine's.
    """
    from trapdoor.sim import surge_by_load

    config = surge_by_load(seed, surge_size, post_fraction, control=control)
    assert config.reference_rate_per_s is not None
    scale = reference_rate_per_s / config.reference_rate_per_s
    return Protocol(
        reference_rate_per_s=reference_rate_per_s,
        segments=tuple((a, b, rate * scale) for a, b, rate in config.rate_segments()),
        surge_start_s=config.surge_start_s,
        surge_end_s=config.surge_end_s,
        scenario=config.scenario,
        seed=seed,
    )
