# Thin command-line front end: simulate preset scenarios and classify them.
# The simulator is imported lazily (trapdoor.sweep.default_runner) so the classifier
# path never depends on it.
import argparse
import dataclasses
import json
import sys
from typing import Optional, Sequence

from trapdoor.classifier import Classification, WindowStats, classify
from trapdoor.series import RunSeries
from trapdoor.sweep import (DEFAULT_SCENARIOS, Runner, default_runner, format_table, run_sweep,
                            to_json)

_WINDOW_FIELDS = ('median_ttft_s', 'median_first_call_wait_s', 'never_started_fraction',
                  'hit_rate', 'arrivals_per_hour', 'departures_per_hour', 'goodput_per_hour')


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be at least 1, got %d' % value)
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python3 -m trapdoor',
        description='Trapdoor: simulate agent sessions sharing a prefix cache and classify the run.',
    )
    sub = parser.add_subparsers(dest='command')
    run = sub.add_parser('run', help='simulate a preset scenario and classify it')
    run.add_argument('--scenario', required=True,
                     help='preset name (%s)' % ', '.join(DEFAULT_SCENARIOS))
    run.add_argument('--seed', type=int, default=0, help='random seed (default 0)')
    run.add_argument('--json', action='store_true', help='print one JSON object instead of text')
    sweep = sub.add_parser('sweep', help='classify presets over seeds 0..N-1 and report label counts')
    sweep.add_argument('--seeds', type=_positive_int, default=50,
                       help='number of seeds, run as 0..N-1 (default 50)')
    sweep.add_argument('--scenario', action='append', default=None,
                       help='preset to sweep; repeat for several (default: all presets)')
    sweep.add_argument('--json', action='store_true', help='print one JSON object instead of text')
    return parser


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(value, 4)


def _window_dict(w: WindowStats) -> dict:
    out = dict((name, _round(getattr(w, name))) for name in _WINDOW_FIELDS)
    out.update(start_s=w.start_s, end_s=w.end_s, degraded=w.degraded)
    return out


def _statistics(series: RunSeries, result: Classification) -> dict:
    w1, w2 = result.windows[-2], result.windows[-1]
    tail_departures = (w1.departures_per_hour + w2.departures_per_hour) / 2
    ref = series.reference_rate_per_hour
    return {
        'duration_s': series.duration_s,
        'surge_start_s': series.surge_start_s,
        'surge_end_s': series.surge_end_s,
        'reference_rate_per_hour': _round(ref),
        'pre_trigger_hit_rate': _round(result.pre_trigger_hit_rate),
        'improvement': _round(result.improvement),
        'final_windows': [_window_dict(w1), _window_dict(w2)],
        'tail_departures_per_hour': _round(tail_departures),
        'tail_departures_over_reference': _round(tail_departures / ref) if ref else None,
        'peak_working_set_over_capacity': _round(
            max(series.working_set_tokens) / series.cache_capacity_tokens
            if series.cache_capacity_tokens > 0 else None),
    }


def _show(value: object) -> str:
    return 'n/a' if value is None else str(value)


def _print_run(name: str, seed: int, result: Classification, stats: dict) -> None:
    print('scenario: %s (seed %d)' % (name, seed))
    print('label:    %s' % result.label.value)
    print('reason:   %s' % result.reason)
    print('  %-34s %s' % ('pre_trigger_hit_rate', _show(stats['pre_trigger_hit_rate'])))
    print('  %-34s %s' % ('improvement', _show(stats['improvement'])))
    ratio = stats['tail_departures_over_reference']
    print('  %-34s %s%s' % ('tail_departures_per_hour', _show(stats['tail_departures_per_hour']),
                            '' if ratio is None else ' (%.3f of reference rate)' % ratio))
    for key in ('duration_s', 'surge_start_s', 'surge_end_s', 'reference_rate_per_hour',
                'peak_working_set_over_capacity'):
        print('  %-34s %s' % (key, _show(stats[key])))
    for tag, w in zip(('W1', 'W2'), stats['final_windows']):
        print('  %s [%.0f, %.0f) s %s' % (tag, w['start_s'], w['end_s'],
                                          'degraded' if w['degraded'] else 'not degraded'))
        for name in _WINDOW_FIELDS:
            print('    %-32s %s' % (name, _show(w[name])))


def _run(args: argparse.Namespace, runner: Runner) -> int:
    try:
        series = runner(args.scenario, args.seed)
        result = classify(series)
    except ValueError as exc:
        print('error: %s' % exc, file=sys.stderr)
        return 2
    stats = _statistics(series, result)
    if args.json:
        print(json.dumps({
            'scenario': args.scenario,
            'seed': args.seed,
            'label': result.label.value,
            'reason': result.reason,
            'statistics': stats,
        }, sort_keys=True))
    else:
        _print_run(args.scenario, args.seed, result, stats)
    return 0


def _sweep(args: argparse.Namespace, runner: Runner) -> int:
    scenarios = tuple(args.scenario) if args.scenario else DEFAULT_SCENARIOS
    try:
        summaries = run_sweep(args.seeds, scenarios, runner)
    except ValueError as exc:
        print('error: %s' % exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(to_json(args.seeds, summaries), sort_keys=True))
    else:
        print(format_table(args.seeds, summaries))
    return 0


def main(argv: Optional[Sequence[str]] = None, runner: Optional[Runner] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2
    run_fn = runner if runner is not None else default_runner
    if args.command == 'run':
        return _run(args, run_fn)
    if args.command == 'sweep':
        return _sweep(args, run_fn)
    parser.print_help(sys.stderr)
    return 2
