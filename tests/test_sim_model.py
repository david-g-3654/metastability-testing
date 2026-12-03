import math
from dataclasses import replace

import pytest

import trapdoor.sim as sim
from trapdoor.series import RunSeries
from trapdoor.sim import (INTERVENTIONS, KILL_RECOVERY_BOUND_S, POST_SURGE_HIGH_FRACTION,
                          POST_SURGE_LOW_FRACTION, SCENARIOS, SimConfig, intervention, scenario,
                          simulate, with_post_surge_rate)
from trapdoor.sim import model as model_mod

_CACHE = {}


def _run(name, seed):
    key = (name, seed)
    if key not in _CACHE:
        _CACHE[key] = simulate(scenario(name, seed))
    return _CACHE[key]


def _count(per_hour, bin_s):
    return int(round(sum(per_hour) * bin_s / 3600.0))


# -- API (SEAM 2) ---------------------------------------------------------------

def test_exports_match_seam():
    for name in ('INTERVENTIONS', 'KILL_RECOVERY_BOUND_S', 'POST_SURGE_HIGH_FRACTION',
                 'POST_SURGE_LOW_FRACTION', 'SCENARIOS', 'SimConfig', 'intervention',
                 'scenario', 'simulate', 'with_post_surge_rate'):
        assert name in sim.__all__
    assert SCENARIOS == ('healthy', 'recovering', 'overloaded', 'trapped')
    assert INTERVENTIONS == ('kill_surge_sessions', 'post_surge_low', 'post_surge_high')
    assert 0 < KILL_RECOVERY_BOUND_S <= 300.0
    assert POST_SURGE_LOW_FRACTION == 0.1 and POST_SURGE_HIGH_FRACTION == 0.2


def test_scenario_and_intervention_reject_unknown_names():
    with pytest.raises(ValueError) as excinfo:
        scenario('meltdown')
    for name in SCENARIOS:
        assert name in str(excinfo.value)
    with pytest.raises(ValueError) as excinfo:
        intervention('trapped')
    for name in INTERVENTIONS:
        assert name in str(excinfo.value)


def test_presets_share_reference_and_half_base_rate():
    for name in SCENARIOS:
        cfg = scenario(name, 5)
        assert isinstance(cfg, SimConfig)
        assert cfg.seed == 5 and cfg.scenario == name
        assert cfg.bin_s == 60 and cfg.duration_s % 60 == 0
        assert cfg.base_rate_per_s == pytest.approx(0.5 * cfg.reference_rate_per_s)
        assert cfg.reference_rate_per_s == pytest.approx(cfg.warm_critical_rate_per_s())
    assert scenario('trapped').seed == 0


def test_interventions_differ_from_trapped_only_as_specified():
    for seed in (0, 3):
        trapped = scenario('trapped', seed)
        kill = intervention('kill_surge_sessions', seed)
        assert kill == replace(trapped, scenario='kill_surge_sessions',
                               kill_surge_sessions_at_s=kill.kill_surge_sessions_at_s)
        assert kill.kill_surge_sessions_at_s >= trapped.surge_end_s
        low, high = intervention('post_surge_low', seed), intervention('post_surge_high', seed)
        assert low.duration_s == high.duration_s >= trapped.duration_s
        for cfg, frac in ((low, POST_SURGE_LOW_FRACTION), (high, POST_SURGE_HIGH_FRACTION)):
            assert cfg == replace(trapped, scenario=cfg.scenario, duration_s=cfg.duration_s,
                                  post_surge_factor=cfg.post_surge_factor)
            assert cfg.base_rate_per_s * cfg.post_surge_factor == pytest.approx(
                frac * cfg.reference_rate_per_s)


def test_with_post_surge_rate():
    cfg = with_post_surge_rate(scenario('trapped'), 0.3)
    assert cfg.post_surge_factor == pytest.approx(0.6)
    assert replace(cfg, post_surge_factor=1.0) == scenario('trapped')
    with pytest.raises(ValueError):
        with_post_surge_rate(scenario('healthy'), 0.1)  # no surge
    with pytest.raises(ValueError):
        with_post_surge_rate(replace(scenario('trapped'), reference_rate_per_s=None), 0.1)
    with pytest.raises(ValueError):
        with_post_surge_rate(scenario('trapped'), 0.0)  # factor must stay positive


def test_simulate_rejects_non_config():
    with pytest.raises(TypeError):
        simulate({'seed': 0})


# -- determinism and series metadata -------------------------------------------

def test_same_seed_gives_equal_series_and_different_seed_does_not():
    assert simulate(scenario('trapped', 0)) == _run('trapped', 0)
    assert _run('trapped', 0) != _run('trapped', 1)


def test_series_metadata_and_bins():
    s = _run('trapped', 1)
    cfg = scenario('trapped', 1)
    assert isinstance(s, RunSeries)
    assert (s.scenario, s.seed) == ('trapped', 1)
    assert len(s.t) == cfg.duration_s / cfg.bin_s
    assert all(s.t[i] == i * cfg.bin_s for i in range(len(s.t)))
    assert (s.surge_start_s, s.surge_end_s) == (cfg.surge_start_s, cfg.surge_end_s)
    assert s.cache_capacity_tokens == cfg.cache_capacity_tokens
    assert (s.slowdown_limit, s.itl_slo_s, s.itl_ok_fraction_min) == (
        cfg.slowdown_limit, cfg.itl_slo_s, cfg.itl_ok_fraction_min)
    assert s.reference_rate_per_hour == pytest.approx(cfg.reference_rate_per_s * 3600.0)
    assert s.kill_surge_sessions_at_s is None
    k = simulate(intervention('kill_surge_sessions', 1))
    assert k.kill_surge_sessions_at_s == intervention('kill_surge_sessions').kill_surge_sessions_at_s


def test_offered_matches_configured_schedule():
    # Equal up to float rounding: offered is (base * factor) * 3600, the check
    # (base * 3600) * factor.
    s = _run('trapped', 0)
    cfg = scenario('trapped', 0)
    base = cfg.base_rate_per_s * 3600.0
    for t, offered in zip(s.t, s.offered_per_hour):
        if cfg.surge_start_s <= t < cfg.surge_end_s:
            assert offered == pytest.approx(base * cfg.surge_factor, rel=1e-12)
        elif t >= cfg.surge_end_s:
            assert offered == pytest.approx(base * cfg.post_surge_factor, rel=1e-12)
        else:
            assert offered == pytest.approx(base, rel=1e-12)


def test_offered_averages_a_rate_change_inside_a_bin():
    cfg = SimConfig(duration_s=120.0, bin_s=30.0, base_rate_per_s=1.0, surge_factor=3.0,
                    surge_start_s=30.0, surge_end_s=60.0)
    assert cfg.mean_rate(0.0, 60.0) == pytest.approx(2.0)
    assert model_mod.offered_per_hour(cfg) == [3600.0, 10800.0, 3600.0, 3600.0]


def test_arrivals_rise_by_surge_factor_inside_surge():
    inside, before = [], []
    for seed in (0, 1, 2):
        s = _run('trapped', seed)
        inside += [a for t, a in zip(s.t, s.arrivals_per_hour)
                   if s.surge_start_s <= t < s.surge_end_s]
        before += [a for t, a in zip(s.t, s.arrivals_per_hour) if t < s.surge_start_s]
    ratio = (sum(inside) / len(inside)) / (sum(before) / len(before))
    factor = scenario('trapped').surge_factor
    assert 0.85 * factor <= ratio <= 1.15 * factor, ratio
    rate = scenario('trapped').base_rate_per_s * 3600.0
    assert sum(before) / len(before) == pytest.approx(rate, rel=0.1)


# -- service model ---------------------------------------------------------------

def test_itl_rises_with_busy_slots_and_crosses_the_slo():
    cfg = scenario('healthy')
    itls = [cfg.itl_s(b) for b in range(cfg.num_slots + 1)]
    assert itls == sorted(itls)
    assert itls[0] == cfg.itl_idle_s and itls[-1] == cfg.itl_full_s
    assert cfg.itl_s(cfg.num_slots // 2) < cfg.itl_slo_s  # healthy occupancy
    assert cfg.itl_s(cfg.num_slots) > cfg.itl_slo_s       # saturation
    assert cfg.itl_s(10 * cfg.num_slots) == cfg.itl_full_s


def test_warm_critical_rate_formula():
    cfg = SimConfig(turns_min=2, turns_max=4, initial_context_tokens=1000,
                    context_growth_tokens=500, prefill_tokens_per_s=500.0, output_tokens=10,
                    itl_full_s=0.1, num_slots=4)
    work = (1000 + 2 * 500) / 500.0 + 3 * 10 * 0.1
    assert cfg.warm_session_work_s(0.1) == pytest.approx(work)
    # At warm saturation only the decoding share of slots sets the ITL, and
    # that share depends on the ITL: the result is a fixed point. The mean
    # number of decoding calls is not rounded to a whole number.
    itl = cfg.warm_saturation_itl_s()
    decode = 3 * 10 * itl
    share = decode / (cfg.warm_session_work_s(0.0) + decode)
    assert itl == pytest.approx(cfg.itl_s(cfg.num_slots * share), rel=1e-9)
    assert cfg.num_slots * share != pytest.approx(round(cfg.num_slots * share))
    assert cfg.itl_idle_s <= itl < cfg.itl_full_s
    assert cfg.warm_critical_rate_per_s() == pytest.approx(4 / cfg.warm_session_work_s(itl))


def _itl_ok_of_second_session(second_arrival_s):
    """Two one-call sessions on two slots; the ITL-ok fraction of the second."""
    cfg = replace(scenario('healthy', 0), num_slots=2, turns_min=1, turns_max=1,
                  duration_s=600.0)
    assert cfg.itl_s(1) <= cfg.itl_slo_s < cfg.itl_s(2)
    m = model_mod._Model(cfg)
    m.schedule_next_arrival = lambda: None
    done = []
    record = m.rec.record_departure
    m.rec.record_departure = lambda t, sd, ok, a: (done.append((t, ok)), record(t, sd, ok, a))
    m.loop.schedule(0.0, m.on_arrival)
    m.loop.schedule(second_arrival_s, m.on_arrival)
    m.run()
    assert len(done) == 2
    return sorted(done)[-1][1], cfg  # the second session finishes last


def test_itl_counts_decoding_calls_not_prefilling_ones():
    cfg = replace(scenario('healthy', 0), num_slots=2)
    prefill = cfg.initial_context_tokens / cfg.prefill_tokens_per_s
    # Second call starts while the first is still prefilling: it decodes alone.
    ok, _ = _itl_ok_of_second_session(0.5 * prefill)
    assert ok == 1.0
    # Second call starts while the first is decoding: two decoders, ITL over the SLO.
    ok, _ = _itl_ok_of_second_session(prefill + 0.1)
    assert ok == 0.0


def _single_session(cfg):
    """Run the model with exactly one session arriving at t=0."""
    m = model_mod._Model(cfg)
    m.schedule_next_arrival = lambda: None
    done = []
    record = m.rec.record_departure

    def capture(time, slowdown, ok, arrival):
        done.append((slowdown, ok))
        record(time, slowdown, ok, arrival)

    m.rec.record_departure = capture
    m.loop.schedule(0.0, m.on_arrival)
    series = m.run()
    return m, series, done


def test_single_uncontended_session_is_good_with_expected_hits_and_samples():
    cfg = replace(scenario('healthy', 7), duration_s=7200.0, turns_min=20, turns_max=20)
    m, s, done = _single_session(cfg)
    assert done == [(pytest.approx(1.0), 1.0)]
    S, I, g = cfg.shared_prefix_tokens, cfg.initial_context_tokens, cfg.context_growth_tokens
    private = [I + k * g for k in range(20)]
    assert sum(m.rec.prompt_tokens) == sum(S + p for p in private)
    # The shared prefix always hits; each private prefix is cached up to whole blocks.
    block = cfg.cache_block_tokens
    cached = [S] + [S + (p // block) * block for p in private[:-1]]
    assert sum(m.rec.cached_tokens) == sum(cached)
    ttfts = [x for b in s.ttft_s for x in b]
    assert len(ttfts) == 20
    assert ttfts[0] == pytest.approx(I / cfg.prefill_tokens_per_s + cfg.itl_s(1))
    assert [x for b in s.first_call_wait_s for x in b] == [0.0]
    assert _count(s.goodput_per_hour, cfg.bin_s) == _count(s.departures_per_hour, cfg.bin_s) == 1
    assert sum(s.never_started_per_hour) == 0
    assert s.working_set_tokens[-1] == 0


def test_single_session_with_small_cache_still_hits_shared_prefix():
    cfg = replace(scenario('healthy', 7), duration_s=7200.0, turns_min=5, turns_max=5,
                  cache_capacity_tokens=cfg_shared() + 100.0)
    m, s, done = _single_session(cfg)
    assert sum(m.rec.cached_tokens) == 5 * cfg.shared_prefix_tokens
    # No private block fits, so the unloaded reference is cold too.
    assert done[0][0] == pytest.approx(1.0)


def cfg_shared():
    return float(scenario('healthy').shared_prefix_tokens)


def test_saturated_itl_fails_goodput_even_when_fast_enough():
    # One slot, so every call runs at full occupancy: ITL itl_full_s > SLO.
    cfg = replace(scenario('healthy', 2), num_slots=1, duration_s=7200.0, turns_min=3,
                  turns_max=3)
    m, s, done = _single_session(cfg)
    assert done[0][1] == 0.0
    assert sum(s.departures_per_hour) > 0 and sum(s.goodput_per_hour) == 0


def _accounting(cfg):
    m = model_mod._Model(cfg)
    s = m.run()
    b = cfg.bin_s
    arrivals = _count(s.arrivals_per_hour, b)
    departures = _count(s.departures_per_hour, b)
    removed = _count(s.removed_per_hour, b)
    return m, s, arrivals, departures, removed


@pytest.mark.parametrize('name', ['trapped', 'kill_surge_sessions'])
def test_arrivals_equal_departures_plus_removed_plus_live(name):
    cfg = scenario(name, 0) if name in SCENARIOS else intervention(name, 0)
    m, s, arrivals, departures, removed = _accounting(cfg)
    assert arrivals == departures + removed + len(m.sessions)
    assert (removed > 0) == (name == 'kill_surge_sessions')
    assert m.free_slots + len(m.in_service) == cfg.num_slots
    assert s.working_set_tokens[-1] == sum(cfg.shared_prefix_tokens + x.private
                                           for x in m.sessions.values())
    never = sum(1 for x in m.sessions.values() if not x.started)
    if name == 'trapped':
        assert _count(s.never_started_per_hour, cfg.bin_s) == never > 0


def test_kill_removes_queued_in_service_and_gap_sessions():
    cfg = replace(scenario('trapped', 0), duration_s=4800.0, kill_surge_sessions_at_s=3000.0)
    m = model_mod._Model(cfg)
    seen = {}
    original = m.kill_surge_sessions

    def spy():
        victims = [x for x in m.sessions.values() if x.in_surge]
        seen['queued'] = sum(1 for x in victims if x.sid in m.queue)
        seen['service'] = sum(1 for x in victims if x.sid in m.in_service)
        seen['gap'] = len(victims) - seen['queued'] - seen['service']
        seen['unstarted'] = sum(1 for x in victims if not x.started)
        seen['n'] = len(victims)
        original()
        assert not any(x.in_surge for x in m.sessions.values())
        assert all(sid in m.sessions for sid in m.queue)
        assert m.in_service <= set(m.sessions)
        assert m.free_slots == 0 or not m.queue

    m.kill_surge_sessions = spy
    s = m.run()
    assert seen['queued'] > 0 and seen['service'] > 0 and seen['gap'] > 0
    kill_bin = int(3000.0 // cfg.bin_s)
    assert s.removed_per_hour[kill_bin] * cfg.bin_s / 3600.0 == pytest.approx(seen['n'])
    assert sum(s.removed_per_hour) == s.removed_per_hour[kill_bin]
    # Surge-window sessions that never started are charged to their arrival bins.
    surge_bins = range(int(cfg.surge_start_s // 60), int(cfg.surge_end_s // 60))
    charged = sum(s.never_started_per_hour[i] for i in surge_bins) * 60 / 3600.0
    assert charged == pytest.approx(seen['unstarted'])


# -- config validation -----------------------------------------------------------

@pytest.mark.parametrize('changes', [
    {'base_rate_per_s': 0.0},
    {'base_rate_per_s': -1.0},
    {'base_rate_per_s': math.inf},
    {'cache_capacity_tokens': 0.0},
    {'cache_capacity_tokens': 20000.0},  # not larger than the shared prefix
    {'num_slots': 0},
    {'num_slots': 2.5},
    {'turns_min': 5, 'turns_max': 4},
    {'prefill_tokens_per_s': 0.0},
    {'output_tokens': 0},
    {'itl_idle_s': 0.0},
    {'itl_full_s': 0.01},
    {'itl_power': 0.0},
    {'itl_slo_s': 0.0},
    {'itl_ok_fraction_min': 1.5},
    {'itl_ok_fraction_min': -0.1},
    {'cache_block_tokens': 0},
    {'shared_prefix_tokens': -1},
    {'gap_mean_s': 0.0},
    {'duration_s': 6030.0},
    {'surge_start_s': 1800.0, 'surge_end_s': None},
    {'surge_start_s': None, 'surge_end_s': 2400.0},
    {'surge_start_s': 2400.0, 'surge_end_s': 1800.0},
    {'surge_start_s': 1830.0},
    {'surge_end_s': 9000.0},
    {'surge_factor': 0.0},
    {'post_surge_factor': -1.0},
    {'reference_rate_per_s': 0.0},
    {'reference_rate_per_s': math.nan},
    {'kill_surge_sessions_at_s': 2300.0},   # before surge_end_s
    {'kill_surge_sessions_at_s': 6000.0},   # not before duration_s
    {'kill_surge_sessions_at_s': math.inf},
    {'initial_context_tokens': -1},
    {'seed': 1.5},
    {'slowdown_limit': 0.0},
    {'base_rate_per_s': 1e-200, 'surge_factor': 1e-200},
    {'base_rate_per_s': 1e-200, 'post_surge_factor': 1e-200},
    {'base_rate_per_s': 1e200, 'surge_factor': 1e200},
])
def test_invalid_configs_raise(changes):
    with pytest.raises(ValueError):
        replace(scenario('trapped'), **changes)


def test_kill_needs_a_surge():
    with pytest.raises(ValueError):
        replace(scenario('healthy'), kill_surge_sessions_at_s=3000.0)
