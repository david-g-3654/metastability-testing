# SEAM 5 regime contract for the simulator presets, checked with the SEAM 3
# window statistics written out here (no classifier import).
from dataclasses import replace

import pytest

from trapdoor.sim import SCENARIOS, scenario, simulate

SEEDS = (0, 1, 2)
_CACHE = {}


def run(name, seed):
    key = (name, seed)
    if key not in _CACHE:
        _CACHE[key] = simulate(scenario(name, seed))
    return _CACHE[key]


def bins(s, a, b):
    return [i for i, t in enumerate(s.t) if t >= a and t + s.bin_s <= b]


def sustain(s, a, b):
    ix = bins(s, a, b)
    return sum(s.goodput_per_hour[i] for i in ix) / sum(s.arrivals_per_hour[i] for i in ix)


def hit(s, a, b):
    vals = [s.hit_rate[i] for i in bins(s, a, b) if s.hit_rate[i] is not None]
    return sum(vals) / len(vals)


def offered(s, a, b):
    ix = bins(s, a, b)
    return sum(s.offered_per_hour[i] for i in ix) / len(ix)


def tail(s):
    end = s.duration_s
    return end - 900.0, end


def base(s):
    return 600.0, s.surge_start_s


def post1(s):
    return s.surge_end_s, s.surge_end_s + 900.0


def test_window_helpers_on_known_series():
    s = run('trapped', 0)
    assert bins(s, 0.0, 120.0) == [0, 1]
    assert bins(s, 30.0, 150.0) == [1]


@pytest.mark.parametrize('seed', SEEDS)
def test_healthy(seed):
    s = run('healthy', seed)
    assert s.surge_start_s is None and s.surge_end_s is None
    assert sustain(s, *tail(s)) >= 0.9
    assert hit(s, *tail(s)) >= 0.75
    assert max(s.working_set_tokens) / s.cache_capacity_tokens < 1.5


def test_healthy_is_trapped_without_surge():
    trapped, healthy = scenario('trapped', 4), scenario('healthy', 4)
    assert healthy == replace(trapped, scenario='healthy', surge_factor=1.0,
                              surge_start_s=None, surge_end_s=None, post_surge_factor=1.0)
    assert trapped.post_surge_factor == 1.0


@pytest.mark.parametrize('seed', SEEDS)
def test_trapped(seed):
    s = run('trapped', seed)
    assert s.surge_start_s is not None
    assert offered(s, *tail(s)) == offered(s, *base(s))
    sb, hb = sustain(s, *base(s)), hit(s, *base(s))
    assert sb >= 0.9
    assert hb >= 0.75
    assert sustain(s, *tail(s)) <= 0.25 * sb
    assert hit(s, *tail(s)) <= 0.45 * hb
    ws = [s.working_set_tokens[i] for i in bins(s, *tail(s))]
    assert sum(ws) / len(ws) >= 2.0 * s.cache_capacity_tokens


@pytest.mark.parametrize('seed', SEEDS)
def test_recovering(seed):
    s = run('recovering', seed)
    assert s.surge_start_s is not None
    sb, hb = sustain(s, *base(s)), hit(s, *base(s))
    assert sb >= 0.9
    assert hb >= 0.75
    assert sustain(s, *post1(s)) <= 0.6 * sb or hit(s, *post1(s)) <= 0.6 * hb
    assert sustain(s, *tail(s)) >= 0.9 * sb
    assert hit(s, *tail(s)) >= 0.9 * hb


@pytest.mark.parametrize('seed', SEEDS)
def test_overloaded(seed):
    s = run('overloaded', seed)
    assert s.surge_start_s is None
    assert len(set(s.offered_per_hour)) == 1
    assert sustain(s, *tail(s)) <= 0.5


def test_overloaded_rate_exceeds_warm_cache_capacity():
    cfg = scenario('overloaded')
    turns = cfg.turns_min
    prompts = [cfg.initial_context_tokens + k * cfg.context_growth_tokens for k in range(turns)]
    warm_misses = [prompts[0]] + [cfg.context_growth_tokens] * (turns - 1)
    work_s = sum(m / cfg.prefill_tokens_per_s + cfg.decode_s for m in warm_misses)
    assert cfg.base_rate_per_s > cfg.num_slots / work_s


def test_cliff_in_trapped_runs():
    below, above = [], []
    for seed in SEEDS:
        s = run('trapped', seed)
        for w, h in zip(s.working_set_tokens, s.hit_rate):
            if h is None:
                continue
            ratio = w / s.cache_capacity_tokens
            if ratio < 1.0:
                below.append(h)
            elif ratio > 2.5:
                above.append(h)
    assert below and above
    assert sum(below) / len(below) >= 0.75
    assert sum(above) / len(above) <= 0.5


def test_every_scenario_is_covered():
    assert set(SCENARIOS) == {'healthy', 'recovering', 'overloaded', 'trapped'}
