# Thin command-line front end: simulate a preset scenario and classify it.
# The simulator is imported lazily so the classifier path never depends on it.
import argparse
import json
import sys
from typing import Callable, Optional, Sequence

from trapdoor.classifier import classify
from trapdoor.series import RunSeries

Runner = Callable[[str, int], RunSeries]


def _default_runner(name: str, seed: int) -> RunSeries:
    from trapdoor.sim import scenario, simulate
    return simulate(scenario(name, seed=seed))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python3 -m trapdoor',
        description='Trapdoor v0: simulate agent sessions sharing a prefix cache and classify the run.',
    )
    sub = parser.add_subparsers(dest='command')
    run = sub.add_parser('run', help='simulate a preset scenario and classify it')
    run.add_argument('--scenario', required=True,
                     help='preset name (healthy, recovering, overloaded, trapped)')
    run.add_argument('--seed', type=int, default=0, help='random seed (default 0)')
    run.add_argument('--json', action='store_true', help='print one JSON object instead of text')
    return parser


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 4)


def main(argv: Optional[Sequence[str]] = None, runner: Optional[Runner] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command != 'run':
        parser.print_help(sys.stderr)
        return 2
    run_fn = runner if runner is not None else _default_runner
    try:
        series = run_fn(args.scenario, args.seed)
        result = classify(series)
    except ValueError as exc:
        print('error: %s' % exc, file=sys.stderr)
        return 2

    statistics = {
        'baseline_sustain': _round(result.baseline_sustain),
        'baseline_hit_rate': _round(result.baseline_hit_rate),
        'tail_sustain': _round(result.tail_sustain),
        'tail_hit_rate': _round(result.tail_hit_rate),
        'time_to_recover_s': _round(result.time_to_recover_s),
        'duration_s': series.duration_s,
        'surge_start_s': series.surge_start_s,
        'surge_end_s': series.surge_end_s,
        'peak_working_set_over_capacity': _round(
            max(series.working_set_tokens) / series.cache_capacity_tokens
            if series.cache_capacity_tokens > 0 else None),
    }
    if args.json:
        print(json.dumps({
            'scenario': args.scenario,
            'seed': args.seed,
            'label': result.label.value,
            'reason': result.reason,
            'statistics': statistics,
        }, sort_keys=True))
        return 0

    print('scenario: %s (seed %d)' % (args.scenario, args.seed))
    print('label:    %s' % result.label.value)
    print('reason:   %s' % result.reason)
    for key, value in statistics.items():
        print('  %-31s %s' % (key, 'n/a' if value is None else value))
    return 0
