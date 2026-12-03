# SEAM 4 contract for the two controls: killing the surge cohort, and lowering
# post-surge arrivals to a fraction of lambda_ref. Window helpers come from
# tests/test_sim_regimes.py (hand-written SEAM 3 steps, no classifier import).
import statistics

import pytest

from test_sim_regimes import final_windows, pre_trigger, run, trapped_rule, window
from trapdoor.series import RunSeries
from trapdoor.sim import (INTERVENTIONS, KILL_RECOVERY_BOUND_S, POST_SURGE_HIGH_FRACTION,
                          POST_SURGE_LOW_FRACTION, intervention, simulate)

SEEDS = (0, 1, 2)
_CACHE = {}

_PER_BIN = ('offered_per_hour', 'arrivals_per_hour', 'never_started_per_hour',
            'departures_per_hour', 'goodput_per_hour', 'removed_per_hour', 'hit_rate',
            'ttft_s', 'first_call_wait_s', 'working_set_tokens')


def run_intervention(name, seed):
    key = (name, seed)
    if key not in _CACHE:
        _CACHE[key] = simulate(intervention(name, seed))
    return _CACHE[key]


def median_ttft(s, i):
    return statistics.median(s.ttft_s[i]) if s.ttft_s[i] else None


def trapped_departure_fraction(seed):
    """d: trapped-preset departures over the final two windows / lambda_ref."""
    w1, w2 = final_windows(run('trapped', seed))
    s = run('trapped', seed)
    return (w1['departures_per_hour'] + w2['departures_per_hour']) / 2.0 / s.reference_rate_per_hour


def test_interventions_are_named_runs():
    for name in INTERVENTIONS:
        s = run_intervention(name, 0)
        assert isinstance(s, RunSeries) and s.scenario == name and s.seed == 0


# -- control (a): kill the surge cohort ---------------------------------------------------

@pytest.mark.parametrize('seed', SEEDS)
def test_kill_matches_trapped_until_the_kill(seed):
    k, t = run_intervention('kill_surge_sessions', seed), run('trapped', seed)
    kill_bin = int(k.kill_surge_sessions_at_s // k.bin_s)
    assert k.duration_s == t.duration_s
    for field in _PER_BIN:
        assert getattr(k, field)[:kill_bin] == getattr(t, field)[:kill_bin], field
    assert sum(k.removed_per_hour) == k.removed_per_hour[kill_bin] > 0


@pytest.mark.parametrize('seed', SEEDS)
def test_kill_restores_service_within_the_bound(seed):
    s = run_intervention('kill_surge_sessions', seed)
    h0 = pre_trigger(s)['hit_rate']
    kill_bin = int(s.kill_surge_sessions_at_s // s.bin_s)
    for i in range(kill_bin - 5, kill_bin):
        assert s.hit_rate[i] <= h0 - 0.10, (i, s.hit_rate[i])
        assert median_ttft(s, i) > 5.0, (i, median_ttft(s, i))
    first = int((s.kill_surge_sessions_at_s + KILL_RECOVERY_BOUND_S) // s.bin_s)
    if (s.kill_surge_sessions_at_s + KILL_RECOVERY_BOUND_S) % s.bin_s:
        first += 1  # first bin starting at or after kill + bound
    for i in range(first, first + 10):
        assert median_ttft(s, i) <= 5.0, (i, median_ttft(s, i))
        assert s.hit_rate[i] >= h0 - 0.10, (i, s.hit_rate[i])
    assert not final_windows(s)[1]['degraded']


@pytest.mark.parametrize('seed', SEEDS)
def test_kill_counts_removals_not_departures(seed):
    k = run_intervention('kill_surge_sessions', seed)
    kill_bin = int(k.kill_surge_sessions_at_s // k.bin_s)
    removed = k.removed_per_hour[kill_bin] * k.bin_s / 3600.0
    surge = [i for i, x in enumerate(k.t) if k.surge_start_s <= x < k.surge_end_s]
    surge_arrivals = sum(k.arrivals_per_hour[i] for i in surge) * k.bin_s / 3600.0
    assert 0 < removed <= surge_arrivals
    # Removed sessions never complete: after the kill, departures do not exceed
    # the trapped run's by more than the pre-surge and post-surge sessions allow.
    after = range(kill_bin, len(k.t))
    total = lambda s, f: sum(getattr(s, f)[i] for i in after) * s.bin_s / 3600.0
    arrived_by_kill = sum(k.arrivals_per_hour[:kill_bin + 1]) * k.bin_s / 3600.0
    departed_before = sum(k.departures_per_hour[:kill_bin]) * k.bin_s / 3600.0
    assert total(k, 'departures_per_hour') <= (arrived_by_kill - departed_before - removed
                                              + total(k, 'arrivals_per_hour'))


# -- control (b): post-surge arrival rate -----------------------------------------------

@pytest.mark.parametrize('seed', SEEDS)
def test_post_surge_low_recovers(seed):
    s = run_intervention('post_surge_low', seed)
    assert s.offered_per_hour[-1] == pytest.approx(
        POST_SURGE_LOW_FRACTION * s.reference_rate_per_hour)
    assert not final_windows(s)[1]['degraded']
    assert not trapped_rule(s)


@pytest.mark.parametrize('seed', SEEDS)
def test_post_surge_high_stays_trapped(seed):
    s = run_intervention('post_surge_high', seed)
    assert s.offered_per_hour[-1] == pytest.approx(
        POST_SURGE_HIGH_FRACTION * s.reference_rate_per_hour)
    assert trapped_rule(s)
    # Still degraded, not dead.
    w1, w2 = final_windows(s)
    assert w1['departures_per_hour'] > 0 and w2['departures_per_hour'] > 0
    assert 0.15 <= w2['hit_rate'] <= 0.45


@pytest.mark.parametrize('seed', SEEDS)
def test_threshold_relation_against_trapped_departures(seed):
    # Priority (1) of SEAM 4: low < d < high, with d measured on the trapped preset.
    d = trapped_departure_fraction(seed)
    assert POST_SURGE_LOW_FRACTION < d < POST_SURGE_HIGH_FRACTION, d


def test_trapped_departure_fraction_is_measured_on_the_trapped_tail():
    s = run('trapped', 0)
    tail = window(s, s.duration_s - 2400.0, s.duration_s)
    assert trapped_departure_fraction(0) == pytest.approx(
        tail['departures_per_hour'] / s.reference_rate_per_hour)


# -- no control: the trap sustains itself -----------------------------------------

# Long enough for the last surge session to leave the trapped preset (about
# 27000 s at seed 0) with time to spare; runs in under a second per seed.
_LEFT_ALONE_DURATION_S = 40020.0


def _left_alone(seed):
    """The trapped preset run long, tracking surge departures and live base sessions."""
    from dataclasses import replace

    from trapdoor.sim import model as model_mod
    from trapdoor.sim import scenario

    cfg = replace(scenario('trapped', seed), duration_s=_LEFT_ALONE_DURATION_S)
    m = model_mod._Model(cfg)
    last_surge_departure = [None]
    base_live = []  # live non-surge sessions at the end of each bin
    on_call_done = m.on_call_done

    def tracking_call_done(sid):
        s = m.sessions.get(sid)
        leaving = s is not None and s.in_surge and s.calls_done + 1 >= s.turns
        on_call_done(sid)
        if leaving:
            last_surge_departure[0] = m.loop.now

    sample = m.sample_working_set

    def tracking_sample(i):
        base_live.append(sum(1 for s in m.sessions.values() if not s.in_surge))
        sample(i)

    m.on_call_done = tracking_call_done
    m.sample_working_set = tracking_sample
    series = m.run()
    surge_live_at_end = sum(1 for s in m.sessions.values() if s.in_surge)
    return series, last_surge_departure[0], base_live, surge_live_at_end


@pytest.mark.parametrize('seed', SEEDS)
def test_trap_outlives_the_surge_sessions(seed):
    # The paper's evidence that the trap is self-sustaining: left alone, base
    # sessions keep accumulating after the last burst session has gone.
    s, last, base_live, surge_live = _left_alone(seed)
    assert surge_live == 0 and last is not None
    at_last = base_live[int(last // s.bin_s)]
    assert base_live[-1] > at_last
    end_window = window(s, s.duration_s - 1200.0, s.duration_s)
    assert end_window['hit_rate'] <= pre_trigger(s)['hit_rate'] - 0.10
    ttfts = [x for samples in s.ttft_s[-20:] for x in samples]
    assert statistics.median(ttfts) > 5.0
