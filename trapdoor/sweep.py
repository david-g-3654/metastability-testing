# Seed sweep: run each preset over seeds 0..N-1, classify every run and report
# label counts and the trapped probability with a 95% Wilson score interval.
# Pure over an injectable runner; the simulator is imported lazily by default_runner.
import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

from trapdoor.classifier import ClassifierConfig, classify
from trapdoor.series import Label, RunSeries

Runner = Callable[[str, int], RunSeries]

# Preset names, matching trapdoor.sim.SCENARIOS (checked by tests/test_end_to_end.py);
# repeated here so the sweep never imports the simulator just to list presets.
DEFAULT_SCENARIOS = ('healthy', 'recovering', 'overloaded', 'trapped')

# Two-sided 95% normal quantile.
Z_95 = 1.959963984540054


def default_runner(name: str, seed: int) -> RunSeries:
    """Simulate a preset scenario. Imports the simulator only when called."""
    from trapdoor.sim import scenario, simulate
    return simulate(scenario(name, seed=seed))


def wilson_interval(k: int, n: int, z: float = Z_95) -> Tuple[float, float]:
    """Wilson score interval for k successes out of n trials, clamped to [0, 1]."""
    if n <= 0:
        raise ValueError('wilson_interval needs n > 0, got %r' % (n,))
    if not 0 <= k <= n:
        raise ValueError('wilson_interval needs 0 <= k <= n, got k=%r, n=%r' % (k, n))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


@dataclass(frozen=True)
class PresetSummary:
    scenario: str
    n: int
    counts: Dict[str, int]          # label value -> runs, every Label present
    trapped: int
    p_trapped: float
    wilson95: Tuple[float, float]


def summarise(name: str, labels: Sequence[Label]) -> PresetSummary:
    n = len(labels)
    counts = dict((label.value, 0) for label in Label)
    for label in labels:
        counts[label.value] += 1
    k = counts[Label.TRAPPED.value]
    return PresetSummary(scenario=name, n=n, counts=counts, trapped=k, p_trapped=k / n,
                         wilson95=wilson_interval(k, n))


def run_sweep(seeds: int, scenarios: Sequence[str], runner: Runner,
              config: Optional[ClassifierConfig] = None) -> Tuple[PresetSummary, ...]:
    """Classify runner(name, seed) for seeds 0..seeds-1 per scenario, in the given order.

    Raises ValueError for seeds < 1, an empty scenario list, or whatever the runner or
    classifier raise (unknown scenario, run too short).
    """
    if seeds < 1:
        raise ValueError('seeds must be at least 1, got %r' % (seeds,))
    if not scenarios:
        raise ValueError('at least one scenario is needed')
    out = []
    for name in scenarios:
        labels = [classify(runner(name, seed), config).label for seed in range(seeds)]
        out.append(summarise(name, labels))
    return tuple(out)


def to_json(seeds: int, summaries: Sequence[PresetSummary]) -> dict:
    return {
        'seeds': seeds,
        'scenarios': dict(
            (s.scenario, {
                'n': s.n,
                'counts': dict(s.counts),
                'trapped': s.trapped,
                'p_trapped': round(s.p_trapped, 4),
                'wilson95': [round(s.wilson95[0], 4), round(s.wilson95[1], 4)],
            }) for s in summaries),
    }


def format_table(seeds: int, summaries: Sequence[PresetSummary]) -> str:
    labels = [label.value for label in Label]
    header = '%-22s %5s  ' % ('scenario', 'n') + '  '.join('%10s' % v for v in labels) \
        + '  %9s  %s' % ('P(trap)', '95% Wilson')
    lines = ['seeds 0..%d' % (seeds - 1), header]
    for s in summaries:
        lines.append('%-22s %5d  ' % (s.scenario, s.n)
                     + '  '.join('%10d' % s.counts[v] for v in labels)
                     + '  %9.3f  [%.3f, %.3f]' % (s.p_trapped, s.wilson95[0], s.wilson95[1]))
    return '\n'.join(lines)
