# SEAM 4 regime contract for the simulator presets. The window statistics and
# the TRAPPED rule of SEAM 3 (steps 1-5, default thresholds) are written out
# here so these tests do not depend on trapdoor.classifier.
import statistics
from dataclasses import replace

import pytest

from trapdoor.series import cohort_goodput
from trapdoor.sim import SCENARIOS, scenario, simulate

SEEDS = (0, 1, 2)
WINDOW_S = 1200.0
TTFT_DEGRADED_S = 5.0
FIRST_WAIT_DEGRADED_S = 300.0
NEVER_STARTED_DEGRADED = 0.25
IMPROVEMENT_MIN = 0.25
HIT_DROP_MIN = 0.10
MIN_AFTER_TRIGGER_S = 2100.0
BASELINE_S = 1200.0

_CACHE = {}


def run(name, seed, duration_s=None):
    key = (name, seed, duration_s)
    if key not in _CACHE:
        cfg = scenario(name, seed)
        if duration_s is not None:
            cfg = replace(cfg, duration_s=duration_s)
        _CACHE[key] = simulate(cfg)
    return _CACHE[key]


# The paper's goodput measure (section 3.2): sessions that arrive in the hour
# after the surge, against the same hour of a no-surge control. Runs last long
# enough for both cohorts to finish (a healthy session lasts 15-20 minutes).
COHORT_S = 3600.0
COHORT_RUN_S = 14400.0


def cohort(name, seed):
    s = run(name, seed, COHORT_RUN_S)
    start = scenario('trapped', seed).surge_end_s
    return cohort_goodput(s, start, start + COHORT_S), s


def bins(s, a, b):
    return [i for i, t in enumerate(s.t) if t >= a and t + s.bin_s <= b]


def window(s, a, b):
    ix = bins(s, a, b)
    assert ix, 'window [%r, %r) has no full bin' % (a, b)
    ttft = [x for i in ix for x in s.ttft_s[i]]
    wait = [x for i in ix for x in s.first_call_wait_s[i]]
    arrivals = sum(s.arrivals_per_hour[i] for i in ix)
    never = sum(s.never_started_per_hour[i] for i in ix)
    hits = [s.hit_rate[i] for i in ix if s.hit_rate[i] is not None]
    w = {
        'start_s': a, 'end_s': b,
        'median_ttft_s': statistics.median(ttft) if ttft else None,
        'median_first_call_wait_s': statistics.median(wait) if wait else None,
        'never_started_fraction': never / arrivals if arrivals else None,
        'hit_rate': sum(hits) / len(hits) if hits else None,
        'arrivals_per_hour': arrivals / len(ix),
        'departures_per_hour': sum(s.departures_per_hour[i] for i in ix) / len(ix),
        'goodput_per_hour': sum(s.goodput_per_hour[i] for i in ix) / len(ix),
    }
    w['degraded'] = degraded(w)
    return w


def over(w, key):
    limits = {'median_ttft_s': TTFT_DEGRADED_S,
              'median_first_call_wait_s': FIRST_WAIT_DEGRADED_S}
    v = w[key]
    if v is None:
        return False
    if key == 'never_started_fraction':
        return v >= NEVER_STARTED_DEGRADED
    return v > limits[key]


METRICS = ('median_ttft_s', 'median_first_call_wait_s', 'never_started_fraction')


def degraded(w):
    return any(over(w, k) for k in METRICS)


def final_windows(s):
    end = s.duration_s
    return window(s, end - 2 * WINDOW_S, end - WINDOW_S), window(s, end - WINDOW_S, end)


def pre_trigger(s):
    return window(s, max(0.0, s.surge_start_s - BASELINE_S), s.surge_start_s)


def improvement(w1, w2):
    vals = []
    for k in METRICS:
        if over(w1, k):
            vals.append(0.0 if w2[k] is None else (w1[k] - w2[k]) / w1[k])
    return min(vals) if vals else 0.0


def trapped_rule(s):
    """SEAM 3 step 5 TRAPPED: both final windows degraded, not improving, hit-rate drop."""
    w1, w2 = final_windows(s)
    if not (w1['degraded'] and w2['degraded']):
        return False
    if improvement(w1, w2) >= IMPROVEMENT_MIN:
        return False
    if s.surge_start_s is None or w1['end_s'] - s.surge_start_s < MIN_AFTER_TRIGGER_S:
        return False
    h0 = pre_trigger(s)['hit_rate']
    if h0 is None or w1['hit_rate'] is None or w2['hit_rate'] is None:
        return False
    return h0 - w1['hit_rate'] >= HIT_DROP_MIN and h0 - w2['hit_rate'] >= HIT_DROP_MIN


# -- helper self-checks -----------------------------------------------------------

def test_window_helpers_on_known_series():
    s = run('trapped', 0)
    assert bins(s, 0.0, 120.0) == [0, 1]
    assert bins(s, 30.0, 150.0) == [1]
    w1, w2 = final_windows(s)
    assert (w1['start_s'], w2['end_s']) == (s.duration_s - 2400.0, s.duration_s)


def test_improvement_helper():
    w1 = {'median_ttft_s': 40.0, 'median_first_call_wait_s': 400.0, 'never_started_fraction': 0.0}
    w2 = {'median_ttft_s': 20.0, 'median_first_call_wait_s': 380.0, 'never_started_fraction': 0.0}
    assert improvement(w1, w2) == pytest.approx(0.05)  # the worst active metric
    w2 = dict(w2, median_first_call_wait_s=None)
    assert improvement(w1, w2) == 0.0
    assert improvement({k: 0.0 for k in METRICS}, w2) == 0.0


# -- the four presets ------------------------------------------------------------------

@pytest.mark.parametrize('seed', SEEDS)
def test_healthy(seed):
    s = run('healthy', seed)
    assert s.surge_start_s is None
    w1, w2 = final_windows(s)
    assert not w1['degraded'] and not w2['degraded']
    tail = window(s, s.duration_s - WINDOW_S, s.duration_s)
    assert tail['hit_rate'] >= 0.85
    # Sessions last 15-20 minutes, so within one window departures need not
    # match arrivals (seed to seed the ratio swings by about +-20 %). Check that
    # sessions that finish are good, and that departures keep pace with
    # arrivals over the whole post-warm-up run.
    assert tail['goodput_per_hour'] / tail['departures_per_hour'] >= 0.95
    steady = window(s, 1800.0, s.duration_s)
    assert steady['departures_per_hour'] / steady['arrivals_per_hour'] >= 0.9


@pytest.mark.parametrize('seed', SEEDS)
def test_trapped(seed):
    s = run('trapped', seed)
    pre = pre_trigger(s)
    assert not pre['degraded'] and pre['hit_rate'] >= 0.85
    assert trapped_rule(s)
    w1, w2 = final_windows(s)
    assert 0.15 <= w2['hit_rate'] <= 0.45
    # Degraded, not dead: sessions still complete, but slower than they arrive.
    departures = (w1['departures_per_hour'] + w2['departures_per_hour']) / 2.0
    post_rate = s.offered_per_hour[-1]
    assert 0 < departures < post_rate
    assert w1['departures_per_hour'] > 0 and w2['departures_per_hour'] > 0
    # Goodput by arrival cohort against the no-surge control: the trap at least
    # halves it. (The paper's real run kept about 12 %; here it is 0, see
    # test_trapped_cohort_keeps_some_goodput.)
    good, _ = cohort('trapped', seed)
    control, _ = cohort('healthy', seed)
    assert control > 0
    assert good <= 0.5 * control
    after = [o for t, o in zip(s.t, s.offered_per_hour) if t >= s.surge_end_s]
    before = [o for t, o in zip(s.t, s.offered_per_hour) if t < s.surge_start_s]
    assert set(after) == set(before) and len(set(before)) == 1


@pytest.mark.xfail(strict=True, reason='known gap (docs/simulator.md): every session '
                   'arriving after the surge fails the slowdown limit, so trapped cohort '
                   'goodput is 0, where the paper measured about 12 % of the control')
def test_trapped_cohort_keeps_some_goodput():
    good, _ = cohort('trapped', 0)
    assert good > 0


@pytest.mark.parametrize('seed', SEEDS)
def test_control_cohort_is_all_good(seed):
    control, s = cohort('healthy', seed)
    start = scenario('trapped', seed).surge_end_s
    arrived = sum(a * s.bin_s / 3600.0 for t, a in zip(s.t, s.arrivals_per_hour)
                  if start <= t and t + s.bin_s <= start + COHORT_S)
    assert control >= 0.95 * arrived


@pytest.mark.parametrize('seed', SEEDS)
def test_recovering(seed):
    s = run('recovering', seed)
    w1, w2 = final_windows(s)
    assert w1['degraded']
    assert not w2['degraded'] or improvement(w1, w2) >= IMPROVEMENT_MIN


@pytest.mark.parametrize('seed', SEEDS)
def test_overloaded(seed):
    s = run('overloaded', seed)
    w1, w2 = final_windows(s)
    assert w1['degraded'] and w2['degraded']
    assert improvement(w1, w2) < IMPROVEMENT_MIN
    assert not trapped_rule(s)
    # Preferred form: cache reuse retained.
    h0 = pre_trigger(s)['hit_rate']
    assert abs(w1['hit_rate'] - h0) <= 0.10 and abs(w2['hit_rate'] - h0) <= 0.10
    # Load above lambda_ref after the step.
    assert s.offered_per_hour[-1] > s.reference_rate_per_hour


def test_presets_are_one_workload():
    trapped = scenario('trapped', 4)
    healthy = scenario('healthy', 4)
    assert healthy.surge_start_s is None
    for name in SCENARIOS:
        cfg = scenario(name, 4)
        assert cfg.base_rate_per_s == trapped.base_rate_per_s
        assert cfg.reference_rate_per_s == trapped.reference_rate_per_s
        assert (cfg.turns_min, cfg.turns_max, cfg.num_slots) == (
            trapped.turns_min, trapped.turns_max, trapped.num_slots)
    # The cache sits above the mean healthy working set and well below the
    # trapped one. W counts the shared prefix once per session (W = N * c_mean),
    # so it overstates what the cache holds by (N - 1) * shared_prefix_tokens.
    for seed in SEEDS:
        h, t = run('healthy', seed), run('trapped', seed)
        settled = [w for tt, w in zip(h.t, h.working_set_tokens) if tt >= 1200.0]
        assert sum(settled) / len(settled) < h.cache_capacity_tokens
        assert max(t.working_set_tokens) > 1.5 * t.cache_capacity_tokens
