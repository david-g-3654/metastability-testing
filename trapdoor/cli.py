# Thin command-line front end: simulate preset scenarios and classify them.
# The simulator is imported lazily (trapdoor.sweep.default_runner) so the classifier
# path never depends on it.
import argparse
import dataclasses
import json
import sys
from typing import Callable, Optional, Sequence, Tuple

from trapdoor.classifier import Classification, WindowStats, classify
from trapdoor.series import RunSeries, cohort_counts
from trapdoor.surge_map import (DEFAULT_POST_FRACTIONS, DEFAULT_SEEDS, DEFAULT_SURGES, MapRunner,
                                default_map_runner, format_grid, run_surge_map)
from trapdoor.surge_map import to_json as map_to_json
from trapdoor.sweep import (DEFAULT_SCENARIOS, Runner, default_runner, format_table, run_sweep,
                            to_json)

# (scenario, seed, duration_s) -> (run, its no-surge control), both duration_s long.
CohortRunner = Callable[[str, int, float], Tuple[RunSeries, RunSeries]]
# The paper's cohort (section 3.2): sessions arriving in the hour after the surge.
COHORT_S = 3600.0
DEFAULT_COHORT_DURATION_S = 14400.0
# Below this completed fraction of the control's cohort, the run is too short.
COHORT_FINISHED_MIN = 0.99

_WINDOW_FIELDS = ('median_ttft_s', 'median_first_call_wait_s', 'never_started_fraction',
                  'hit_rate', 'arrivals_per_hour', 'departures_per_hour', 'goodput_per_hour')


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError('must be positive, got %s' % text)
    return value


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
    cohort = sub.add_parser(
        'cohort', help="goodput of the sessions arriving in the hour after the surge, "
                       "against a no-surge control (the paper's measure)")
    cohort.add_argument('--scenario', default='trapped',
                        help='preset with a surge (default trapped)')
    cohort.add_argument('--seed', type=int, default=0, help='random seed (default 0)')
    cohort.add_argument('--duration', type=float, default=DEFAULT_COHORT_DURATION_S,
                        help='run length in seconds for the run and its control, long enough '
                             'for the cohort to finish (default %.0f)' % DEFAULT_COHORT_DURATION_S)
    cohort.add_argument('--json', action='store_true', help='print one JSON object instead of text')
    smap = sub.add_parser(
        'surge-map', help='trap map over surge size and post-surge rate (paper section 5.2)')
    smap.add_argument('--seeds', type=_positive_int, default=DEFAULT_SEEDS,
                      help='seeds per cell, run as 0..N-1 (default %d)' % DEFAULT_SEEDS)
    smap.add_argument('--surge', type=_positive_float, action='append', default=None,
                      help='extra load during the surge, 1.0 = +100%%; repeatable '
                           '(default %s)' % ' '.join('%g' % s for s in DEFAULT_SURGES))
    smap.add_argument('--post', type=_positive_float, action='append', default=None,
                      help='post-surge rate as a fraction of lambda_ref; repeatable '
                           '(default 0.1 to 0.9 in steps of 0.1)')
    smap.add_argument('--json', action='store_true', help='print one JSON object instead of text')
    plan = sub.add_parser(
        'harness-plan', help='write the inference-perf config for one real-engine run of the surge protocol')
    plan.add_argument('--out', required=True, help='directory for protocol.json and inference-perf.yaml')
    plan.add_argument('--lref', type=_positive_float, required=True,
                      help="the engine's measured lambda_ref, sessions per second")
    plan.add_argument('--surge', type=float, required=True, help='extra load during the surge, 1.0 = +100%%')
    plan.add_argument('--post', type=_positive_float, required=True,
                      help='post-surge rate as a fraction of lambda_ref')
    plan.add_argument('--seed', type=int, default=0, help='seed for arrivals and sessions (default 0)')
    plan.add_argument('--control', action='store_true', help='the no-surge control of the same schedule')
    plan.add_argument('--token-scale', type=_positive_float, default=1.0,
                      help="multiply the simulator's context token counts by this (default 1)")
    plan.add_argument('--base-url', required=True, help='engine URL, e.g. http://127.0.0.1:8000')
    plan.add_argument('--model', required=True, help='served model name')
    plan.add_argument('--tokenizer', required=True, help='tokenizer name or path for inference-perf')
    plan.add_argument('--server-type', default='vllm', help='inference-perf server type (default vllm)')
    plan.add_argument('--max-model-len', type=_positive_int, default=None,
                      help="the model's context length; inference-perf rejects sessions that exceed it")
    hcls = sub.add_parser('harness-classify', help='classify one real-engine run from its inference-perf reports')
    hcls.add_argument('reports', help="the run's report directory")
    hcls.add_argument('--plan', required=True, help='the directory harness-plan wrote')
    hcls.add_argument('--cache-capacity-tokens', type=_positive_float, required=True,
                      help="the engine's KV cache size in tokens")
    hcls.add_argument('--unloaded-call-s', type=_positive_float, required=True,
                      help='time of one call on an idle engine with a warm cache, seconds')
    hcls.add_argument('--json', action='store_true', help='print one JSON object instead of text')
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


def default_cohort_runner(name: str, seed: int, duration_s: float) -> Tuple[RunSeries, RunSeries]:
    from dataclasses import replace

    from trapdoor.sim import scenario, simulate
    from trapdoor.sim.scenarios import without_surge

    cfg = replace(scenario(name, seed), duration_s=duration_s)
    return simulate(cfg), simulate(without_surge(cfg, 'control'))


def _cohort(args: argparse.Namespace, cohort_runner: CohortRunner) -> int:
    try:
        series, control = cohort_runner(args.scenario, args.seed, args.duration)
        if series.surge_end_s is None:
            raise ValueError('scenario %r has no surge' % args.scenario)
        start = series.surge_end_s
        end = start + COHORT_S
        if end > series.duration_s:
            raise ValueError('run of %.0f s ends before the cohort [%.0f, %.0f) s does; '
                             'raise --duration' % (series.duration_s, start, end))
        run = cohort_counts(series, start, end)
        base = cohort_counts(control, start, end)
    except ValueError as exc:
        print('error: %s' % exc, file=sys.stderr)
        return 2
    ratio = run['good'] / base['good'] if base['good'] > 0 else None
    # In the control nearly every session completes; if many have not, the run
    # is too short for the cohort to finish and the ratio understates both.
    finished = base['completed'] / base['arrivals'] if base['arrivals'] > 0 else None
    short = finished is not None and finished < COHORT_FINISHED_MIN
    out = {
        'scenario': args.scenario,
        'seed': args.seed,
        'duration_s': series.duration_s,
        'cohort_start_s': start,
        'cohort_end_s': end,
        'run': dict((k, round(v, 4)) for k, v in run.items()),
        'control': dict((k, round(v, 4)) for k, v in base.items()),
        'goodput_over_control': _round(ratio),
        'control_completed_fraction': _round(finished),
        'run_too_short': short,
    }
    if args.json:
        print(json.dumps(out, sort_keys=True))
        return 0
    print('scenario: %s (seed %d), cohort: arrivals in [%.0f, %.0f) s, runs of %.0f s'
          % (args.scenario, args.seed, start, end, series.duration_s))
    print('  %-10s %10s %10s %10s' % ('', 'arrivals', 'completed', 'good'))
    for tag, c in (('run', run), ('control', base)):
        print('  %-10s %10.0f %10.0f %10.0f' % (tag, c['arrivals'], c['completed'], c['good']))
    print('  goodput over control: %s' % ('n/a' if ratio is None else '%.3f' % ratio))
    print('  Sessions still live at run end count as not good.')
    if short:
        print('  warning: only %.0f of %.0f control sessions completed by run end; '
              'raise --duration' % (base['completed'], base['arrivals']))
    return 0


def _surge_map(args: argparse.Namespace, map_runner: MapRunner) -> int:
    surges = tuple(args.surge) if args.surge else DEFAULT_SURGES
    posts = tuple(args.post) if args.post else DEFAULT_POST_FRACTIONS
    try:
        cells = run_surge_map(args.seeds, surges, posts, map_runner)
    except ValueError as exc:
        print('error: %s' % exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(map_to_json(args.seeds, cells), sort_keys=True))
    else:
        print(format_grid(args.seeds, cells))
    return 0


def _harness_plan(args: argparse.Namespace) -> int:
    from trapdoor.harness import Workload, surge_protocol, write_plan

    try:
        protocol = surge_protocol(args.lref, args.surge, args.post, seed=args.seed, control=args.control)
        workload = Workload.from_sim(args.token_scale)
        write_plan(args.out, protocol, workload, base_url=args.base_url, model=args.model,
                   tokenizer=args.tokenizer, server_type=args.server_type, max_model_len=args.max_model_len)
    except ValueError as exc:
        print('error: %s' % exc, file=sys.stderr)
        return 2
    print('wrote %s/protocol.json and %s/inference-perf.yaml' % (args.out, args.out))
    print('  schedule:        %s' % protocol.rate_expression())
    print('  duration:        %.0f s, %.0f sessions expected' % (protocol.duration_s, protocol.expected_sessions()))
    print('  longest prompt:  %d tokens' % workload.max_prompt_tokens())
    return 0


def _harness_classify(args: argparse.Namespace) -> int:
    from trapdoor.harness import convert_run, read_protocol

    try:
        protocol = read_protocol(args.plan)
        series = convert_run(args.reports, protocol, cache_capacity_tokens=args.cache_capacity_tokens,
                             unloaded_call_s=args.unloaded_call_s)
        result = classify(series)
    except (OSError, ValueError, KeyError) as exc:
        print('error: %s' % exc, file=sys.stderr)
        return 2
    stats = _statistics(series, result)
    if args.json:
        print(json.dumps({'scenario': protocol.scenario, 'seed': protocol.seed, 'label': result.label.value,
                          'reason': result.reason, 'statistics': stats}, sort_keys=True))
    else:
        _print_run(protocol.scenario or 'real engine', protocol.seed, result, stats)
    return 0


def main(argv: Optional[Sequence[str]] = None, runner: Optional[Runner] = None,
         cohort_runner: Optional[CohortRunner] = None,
         map_runner: Optional[MapRunner] = None) -> int:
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
    if args.command == 'cohort':
        return _cohort(args, cohort_runner if cohort_runner is not None else default_cohort_runner)
    if args.command == 'surge-map':
        return _surge_map(args, map_runner if map_runner is not None else default_map_runner)
    if args.command == 'harness-plan':
        return _harness_plan(args)
    if args.command == 'harness-classify':
        return _harness_classify(args)
    parser.print_help(sys.stderr)
    return 2
