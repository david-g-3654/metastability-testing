from dataclasses import replace

import pytest

from trapdoor.series import RunSeries
from trapdoor.sim import SCENARIOS, SimConfig, scenario, simulate
from trapdoor.sim import model as model_mod

_CACHE = {}


def _run(name, seed):
    key = (name, seed)
    if key not in _CACHE:
        _CACHE[key] = simulate(scenario(name, seed))
    return _CACHE[key]


def test_scenarios_constant_matches_seam():
    assert SCENARIOS == ('healthy', 'recovering', 'overloaded', 'trapped')
    for name in SCENARIOS:
        cfg = scenario(name, 5)
        assert isinstance(cfg, SimConfig)
        assert cfg.seed == 5 and cfg.scenario == name
    assert scenario('trapped').seed == 0


def test_scenario_rejects_unknown_name_listing_valid_ones():
    with pytest.raises(ValueError) as excinfo:
        scenario('meltdown')
    for name in SCENARIOS:
        assert name in str(excinfo.value)


def test_preset_layout():
    for name in SCENARIOS:
        cfg = scenario(name)
        assert cfg.bin_s == 60
        assert cfg.duration_s % 60 == 0
        if cfg.surge_start_s is None:
            assert cfg.surge_end_s is None and cfg.duration_s >= 3600
        else:
            assert cfg.surge_start_s % 60 == 0 and cfg.surge_end_s % 60 == 0
            assert cfg.surge_start_s >= 1800
            assert cfg.duration_s - cfg.surge_end_s >= 3600


def test_same_seed_gives_equal_series():
    a = simulate(scenario('trapped', 0))
    assert a == _run('trapped', 0)


def test_different_seed_gives_different_series():
    assert _run('trapped', 0) != _run('trapped', 1)


def test_series_metadata_and_bins():
    s = _run('trapped', 1)
    cfg = scenario('trapped', 1)
    assert isinstance(s, RunSeries)
    assert (s.scenario, s.seed) == ('trapped', 1)
    assert len(s.t) == cfg.duration_s / cfg.bin_s
    assert all(s.t[i] == i * cfg.bin_s for i in range(len(s.t)))
    assert s.duration_s == cfg.duration_s
    assert (s.surge_start_s, s.surge_end_s) == (cfg.surge_start_s, cfg.surge_end_s)
    assert s.cache_capacity_tokens == cfg.cache_capacity_tokens
    assert s.slowdown_limit == cfg.slowdown_limit
    for field in (s.t, s.offered_per_hour, s.arrivals_per_hour, s.goodput_per_hour,
                  s.hit_rate, s.working_set_tokens):
        assert isinstance(field, tuple)


def test_offered_matches_configured_schedule_exactly():
    s = _run('trapped', 0)
    cfg = scenario('trapped', 0)
    base = cfg.base_rate_per_s * 3600.0
    for t, offered in zip(s.t, s.offered_per_hour):
        if cfg.surge_start_s <= t < cfg.surge_end_s:
            assert offered == base * cfg.surge_factor
        elif t >= cfg.surge_end_s:
            assert offered == base * cfg.post_surge_factor
        else:
            assert offered == base


def test_offered_averages_a_rate_change_inside_a_bin():
    # Surge times must be bin multiples, so check the averaging helper directly.
    cfg = SimConfig(duration_s=120.0, bin_s=30.0, base_rate_per_s=1.0, surge_factor=3.0,
                    surge_start_s=30.0, surge_end_s=60.0)
    assert cfg.mean_rate(0.0, 60.0) == pytest.approx(2.0)
    assert model_mod.offered_per_hour(cfg) == [3600.0, 10800.0, 3600.0, 3600.0]


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def test_arrivals_rise_by_surge_factor_inside_surge():
    for seed in (0, 1, 2):
        s = _run('trapped', seed)
        inside = [a for t, a in zip(s.t, s.arrivals_per_hour)
                  if s.surge_start_s <= t < s.surge_end_s]
        before = [a for t, a in zip(s.t, s.arrivals_per_hour) if t < s.surge_start_s]
        ratio = _mean(inside) / _mean(before)
        assert 3.4 <= ratio <= 4.6, ratio
        assert _mean(before) == pytest.approx(1800.0, rel=0.1)


def test_post_surge_factor_changes_rate_after_surge():
    cfg = replace(scenario('healthy', 3), surge_factor=2.0, surge_start_s=600.0,
                  surge_end_s=1200.0, post_surge_factor=0.25, duration_s=4800.0,
                  cache_capacity_tokens=1e9)
    s = simulate(cfg)
    before = _mean(a for t, a in zip(s.t, s.arrivals_per_hour) if t < 600)
    after = _mean(a for t, a in zip(s.t, s.arrivals_per_hour) if t >= 1200)
    assert after / before == pytest.approx(0.25, rel=0.25)
    assert all(o == 450.0 for t, o in zip(s.t, s.offered_per_hour) if t >= 1200)


def _single_session(cfg):
    """Run the model with exactly one session arriving at t=0."""
    m = model_mod._Model(cfg)
    m.schedule_next_arrival = lambda: None
    slowdowns = []
    record = m.rec.record_completion

    def capture(time, slowdown):
        slowdowns.append(slowdown)
        record(time, slowdown)

    m.rec.record_completion = capture
    m.loop.schedule(0.0, m.on_arrival)
    series = m.run()
    return m, series, slowdowns


def test_single_uncontended_session_has_slowdown_one_and_expected_hit_rate():
    cfg = replace(scenario('healthy', 7), duration_s=3600.0)
    m, s, slowdowns = _single_session(cfg)
    assert slowdowns == [pytest.approx(1.0)]
    turns, c0, inc = cfg.turns_min, cfg.initial_context_tokens, cfg.context_growth_tokens
    prompts = [c0 + k * inc for k in range(turns)]
    cached = [0] + prompts[:-1]
    assert sum(m.rec.prompt_tokens) == sum(prompts)
    assert sum(m.rec.cached_tokens) == sum(cached)
    expected = sum(cached) / float(sum(prompts))  # 270000 / 304000 for the presets
    assert expected == pytest.approx(0.888, abs=0.001)
    served = [h for h in s.hit_rate if h is not None]
    assert served and served[0] < expected  # the first bin holds the cold first call
    assert sum(s.goodput_per_hour) * cfg.bin_s / 3600.0 == 1
    assert s.working_set_tokens[-1] == 0


def test_single_session_with_tiny_cache_misses_every_call():
    cfg = replace(scenario('healthy', 7), duration_s=3600.0, cache_capacity_tokens=1000.0)
    m, s, slowdowns = _single_session(cfg)
    assert sum(m.rec.cached_tokens) == 0
    assert slowdowns == [pytest.approx(1.0)]  # nothing fits, so the ideal is cold too


@pytest.mark.parametrize('changes', [
    {'base_rate_per_s': 0.0},
    {'base_rate_per_s': -1.0},
    {'cache_capacity_tokens': 0.0},
    {'num_slots': 0},
    {'num_slots': 2.5},
    {'turns_min': 5, 'turns_max': 4},
    {'prefill_tokens_per_s': 0.0},
    {'decode_s': -0.1},
    {'gap_mean_s': 0.0},
    {'duration_s': 6030.0},
    {'surge_start_s': 1800.0, 'surge_end_s': None},
    {'surge_start_s': None, 'surge_end_s': 2400.0},
    {'surge_start_s': 2400.0, 'surge_end_s': 1800.0},
    {'surge_start_s': 1830.0},
    {'surge_end_s': 9000.0},
    {'surge_factor': 0.0},
    {'post_surge_factor': -1.0},
    {'initial_context_tokens': -1},
    {'seed': 1.5},
    {'initial_context_tokens': 0, 'context_growth_tokens': 1, 'decode_s': 0.0,
     'turns_min': 1, 'turns_max': 1},
    {'base_rate_per_s': 1e-200, 'surge_factor': 1e-200},
    {'base_rate_per_s': 1e-200, 'post_surge_factor': 1e-200},
    {'base_rate_per_s': 1e200, 'surge_factor': 1e200},
])
def test_invalid_configs_raise(changes):
    with pytest.raises(ValueError):
        replace(scenario('trapped'), **changes)


def test_simulate_rejects_non_config():
    with pytest.raises(TypeError):
        simulate({'seed': 0})
