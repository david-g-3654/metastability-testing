"""Reproduce the two lambda_ref measurements quoted in docs/simulator.md ("λref scale").

1. Capacity: with a cache too large to thrash and arrivals well above lambda_ref,
   every slot stays busy; the call throughput, in sessions/hour (calls / mean
   turns), is compared with lambda_ref.
2. Horizon: at a rate just above lambda_ref the queue builds slowly, so the
   label depends on the run length.

Run from the repository root:  python3 scripts/measure_lref.py [--quick]
--quick uses fewer seeds and a shorter long run (for CI smoke checks).
"""
import argparse
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))

from trapdoor.classifier import classify  # noqa: E402
from trapdoor.sim import model as model_mod  # noqa: E402
from trapdoor.sim import scenario, simulate  # noqa: E402


def _no_thrash(seed, rate_factor, duration_s):
    base = scenario('healthy', seed)
    return replace(base, cache_capacity_tokens=1e9,
                   base_rate_per_s=rate_factor * base.reference_rate_per_s,
                   duration_s=duration_s)


def saturated_capacity(seed, rate_factor=1.4, duration_s=6000.0, from_s=3600.0):
    """Session-equivalent call throughput over [from_s, end) while every slot is busy."""
    cfg = _no_thrash(seed, rate_factor, duration_s)
    m = model_mod._Model(cfg)
    calls = [0]
    idle = [False]
    on_call_done = m.on_call_done

    def counting(sid):
        if m.loop.now >= from_s and sid in m.in_service:
            calls[0] += 1
            if not m.queue:
                idle[0] = True  # a slot could go idle: not saturated
        on_call_done(sid)

    m.on_call_done = counting
    m.run()
    mean_turns = (cfg.turns_min + cfg.turns_max) / 2.0
    hours = (duration_s - from_s) / 3600.0
    sessions_per_hour = calls[0] / mean_turns / hours
    return sessions_per_hour / (cfg.reference_rate_per_s * 3600.0), not idle[0]


def horizon_labels(rate_factor, durations, seeds):
    out = {}
    for duration in durations:
        out[duration] = [classify(simulate(_no_thrash(seed, rate_factor, duration))).label.value
                         for seed in seeds]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args(argv)
    lref = scenario('trapped', 0).reference_rate_per_s * 3600.0
    print('lambda_ref = %.1f sessions/h' % lref)

    print('\n1. Capacity (cache 1e9, arrivals at 1.4 lambda_ref, calls counted from 3600 s)')
    for seed in (0, 1, 2):
        ratio, saturated = saturated_capacity(seed)
        print('   seed %d: call throughput = %.3f lambda_ref%s'
              % (seed, ratio, '' if saturated else '  (a slot went idle: not saturated)'))

    seeds = range(3) if args.quick else range(6)
    durations = (12000.0, 24000.0) if args.quick else (12000.0, 72000.0)
    print('\n2. Horizon (cache 1e9, arrivals at 1.03 lambda_ref, seeds %d to %d)'
          % (seeds[0], seeds[-1]))
    for duration, labels in horizon_labels(1.03, durations, seeds).items():
        overloaded = labels.count('overloaded')
        print('   %6.0f s run: %s  (%d of %d overloaded)'
              % (duration, ' '.join(labels), overloaded, len(labels)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
