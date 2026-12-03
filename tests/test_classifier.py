import dataclasses
import subprocess
import sys

import pytest

from trapdoor.classifier import (Classification, ClassifierConfig, Label, WindowStats,
                                 classify)
from trapdoor.series import RunSeries

BIN = 60.0
END = 7200.0
SURGE = (1800.0, 2400.0)
# Default windows (1200 s) tile [0, 7200) into six: W1 = [4800, 6000), W2 = [6000, 7200).
W1_START, W2_START = 4800.0, 6000.0

GOOD = dict(arrivals=100.0, never=0.0, departures=100.0, goodput=100.0, hit=0.9,
            ttft=(1.0,), wait=(0.5,))


def _make(fn=None, end_s=END, bin_s=BIN, surge=SURGE, **extra):
    """Synthetic RunSeries: every bin is GOOD, updated by fn(t) when given."""
    n = int(round(end_s / bin_s))
    cols = dict((k, []) for k in GOOD)
    for i in range(n):
        values = dict(GOOD)
        if fn is not None:
            values.update(fn(i * bin_s))
        for k in cols:
            cols[k].append(values[k])
    start, stop = surge if surge is not None else (None, None)
    return RunSeries(
        bin_s=bin_s, t=tuple(i * bin_s for i in range(n)),
        offered_per_hour=(100.0,) * n,
        arrivals_per_hour=tuple(cols['arrivals']),
        never_started_per_hour=tuple(cols['never']),
        departures_per_hour=tuple(cols['departures']),
        goodput_per_hour=tuple(cols['goodput']),
        removed_per_hour=(0.0,) * n,
        hit_rate=tuple(cols['hit']),
        ttft_s=tuple(cols['ttft']),
        first_call_wait_s=tuple(cols['wait']),
        working_set_tokens=(500.0,) * n,
        cache_capacity_tokens=1000.0,
        surge_start_s=start, surge_end_s=stop, **extra
    )


def _after(t0, values, until=None):
    """fn applying `values` to bins with t0 <= t < until."""
    def fn(t):
        if t >= t0 and (until is None or t < until):
            return values
        return {}
    return fn


def _phases(*phases):
    """fn from (t0, values) pairs; the latest phase with t0 <= t wins."""
    def fn(t):
        out = {}
        for t0, values in phases:
            if t >= t0:
                out = values
        return out
    return fn


SLOW = dict(ttft=(20.0,), wait=(600.0,), hit=0.3, departures=25.0, goodput=5.0)
TRAPPED_FN = _after(SURGE[0], SLOW)


# ---- label branches ---------------------------------------------------------

def test_healthy_when_neither_final_window_degraded():
    c = classify(_make())
    assert c.label is Label.HEALTHY
    assert c.improvement is None
    assert c.pre_trigger_hit_rate == pytest.approx(0.9)
    assert 'neither final window' in c.reason


def test_degraded_then_fully_recovered_before_final_windows_is_healthy():
    c = classify(_make(_after(SURGE[0], SLOW, until=W1_START)))
    assert c.label is Label.HEALTHY


def test_recovering_when_only_second_to_last_window_degraded():
    c = classify(_make(_after(SURGE[0], SLOW, until=W2_START)))
    assert c.label is Label.RECOVERING
    assert c.improvement is None
    assert 'no longer degraded' in c.reason


def test_overloaded_when_only_final_window_degraded():
    c = classify(_make(_after(W2_START, SLOW)))
    assert c.label is Label.OVERLOADED
    assert c.improvement is None
    assert 'became degraded' in c.reason and 'fallback' in c.reason


def test_trapped():
    c = classify(_make(TRAPPED_FN))
    assert c.label is Label.TRAPPED, c.reason
    assert c.improvement == pytest.approx(0.0)
    assert c.pre_trigger_hit_rate == pytest.approx(0.9)
    assert c.windows[-1].hit_rate == pytest.approx(0.3)
    assert 'cache reuse lost' in c.reason


def test_trapped_with_completions_still_flowing():
    # Degraded, not dead: departures and goodput are reported but not decision inputs.
    c = classify(_make(TRAPPED_FN))
    assert c.windows[-1].departures_per_hour == pytest.approx(25.0)
    assert c.windows[-1].goodput_per_hour == pytest.approx(5.0)
    zero = classify(_make(_after(SURGE[0], dict(SLOW, departures=0.0, goodput=0.0))))
    assert zero.label is Label.TRAPPED


def test_recovering_when_both_degraded_but_improving():
    # W1 TTFT 20 s, W2 TTFT 15 s: improvement exactly 0.25 (inclusive) -> recovering.
    fn = _phases((SURGE[0], SLOW), (W2_START, dict(SLOW, ttft=(15.0,), wait=(450.0,))))
    c = classify(_make(fn))
    assert c.label is Label.RECOVERING, c.reason
    assert c.improvement == pytest.approx(0.25)
    assert 'improving' in c.reason


def test_improvement_just_below_threshold_is_not_recovering():
    fn = _phases((SURGE[0], SLOW), (W2_START, dict(SLOW, ttft=(15.1,), wait=(450.0,))))
    c = classify(_make(fn))
    assert c.label is Label.TRAPPED
    assert c.improvement == pytest.approx(4.9 / 20)


def test_overloaded_when_cache_reuse_retained():
    c = classify(_make(_after(SURGE[0], dict(SLOW, hit=0.88))))
    assert c.label is Label.OVERLOADED
    assert 'cache reuse retained' in c.reason
    assert 'fallback' not in c.reason


def test_overloaded_fallback_without_trigger():
    c = classify(_make(_after(SURGE[0], SLOW), surge=None))
    assert c.label is Label.OVERLOADED
    assert c.pre_trigger_hit_rate is None
    assert 'no trigger' in c.reason


def test_overloaded_fallback_when_windows_end_too_early():
    # Trigger at 4000: W1 ends 2000 s later, < 2100.
    series = _make(_after(4000.0, SLOW), surge=(4000.0, 4600.0))
    c = classify(series)
    assert c.label is Label.OVERLOADED
    assert 'too early' in c.reason


@pytest.mark.parametrize('trigger,label', [(3900.0, Label.TRAPPED), (3901.0, Label.OVERLOADED)])
def test_time_after_trigger_is_inclusive(trigger, label):
    # W1 ends at 6000: 6000 - 3900 = 2100 >= 2100 qualifies; 2099 does not.
    series = _make(_after(trigger, SLOW), surge=(trigger, trigger + 600.0))
    assert classify(series).label is label


def test_overloaded_fallback_when_pre_trigger_hit_rate_undefined():
    fn = _phases((0.0, dict(GOOD, hit=None)), (SURGE[0], SLOW))
    c = classify(_make(fn))
    assert c.label is Label.OVERLOADED
    assert c.pre_trigger_hit_rate is None
    assert 'hit rate undefined' in c.reason


def test_overloaded_fallback_when_window_hit_rate_undefined():
    c = classify(_make(_after(SURGE[0], dict(SLOW, hit=None))))
    assert c.label is Label.OVERLOADED
    assert c.windows[-1].hit_rate is None
    assert 'hit rate undefined' in c.reason


@pytest.mark.parametrize('tail_hit,label', [(0.8, Label.TRAPPED), (0.81, Label.OVERLOADED)])
def test_hit_rate_drop_is_inclusive(tail_hit, label):
    assert classify(_make(_after(SURGE[0], dict(SLOW, hit=tail_hit)))).label is label


def test_trapped_needs_drop_in_both_final_windows():
    fn = _phases((SURGE[0], SLOW), (W2_START, dict(SLOW, hit=0.85)))
    c = classify(_make(fn))
    assert c.label is Label.OVERLOADED
    assert 'retained' in c.reason


# ---- degraded criteria: strict versus inclusive -----------------------------

@pytest.mark.parametrize('values,label', [
    (dict(ttft=(5.0,)), Label.HEALTHY),
    (dict(ttft=(5.01,)), Label.TRAPPED),
    (dict(wait=(300.0,)), Label.HEALTHY),
    (dict(wait=(300.5,)), Label.TRAPPED),
    (dict(never=25.0), Label.TRAPPED),
    (dict(never=24.0), Label.HEALTHY),
])
def test_degraded_thresholds_strict_and_inclusive(values, label):
    c = classify(_make(_after(SURGE[0], dict(values, hit=0.3))))
    assert c.label is label, c.reason


def test_each_criterion_alone_degrades():
    for values, words in ((dict(ttft=(9.0,)), 'median TTFT'),
                          (dict(wait=(900.0,)), 'first-call wait'),
                          (dict(never=50.0), 'never-started')):
        c = classify(_make(_after(SURGE[0], dict(values, hit=0.3))))
        assert c.label is Label.TRAPPED
        assert words in c.reason


# ---- improvement rule -------------------------------------------------------

def test_improvement_is_min_over_active_metrics():
    # TTFT improves 50%, wait only 1/12: min is 1/12 -> not improving.
    fn = _phases((SURGE[0], SLOW), (W2_START, dict(SLOW, ttft=(10.0,), wait=(550.0,))))
    c = classify(_make(fn))
    assert c.improvement == pytest.approx(50.0 / 600.0)
    assert c.label is Label.TRAPPED


def test_metric_not_degraded_in_w1_is_inactive():
    # Wait is under its threshold in W1, so its worsening does not count.
    fn = _phases((SURGE[0], dict(SLOW, wait=(100.0,))),
                 (W2_START, dict(SLOW, ttft=(10.0,), wait=(290.0,))))
    c = classify(_make(fn))
    assert c.improvement == pytest.approx(0.5)
    assert c.label is Label.RECOVERING


def test_undefined_w2_value_contributes_zero():
    # W2 has no TTFT samples but is degraded by its never-started fraction.
    fn = _phases((SURGE[0], dict(SLOW, wait=(1.0,))),
                 (W2_START, dict(SLOW, ttft=(), wait=(), never=60.0)))
    c = classify(_make(fn))
    assert c.windows[-1].median_ttft_s is None
    assert c.improvement == 0.0
    assert c.label is Label.TRAPPED


def test_no_active_metric_gives_zero_improvement():
    cfg = ClassifierConfig(improvement_metrics=('median_first_call_wait_s',))
    fn = _phases((SURGE[0], dict(SLOW, wait=(1.0,))), (W2_START, dict(SLOW, ttft=(1.0,), never=50.0,
                                                                     wait=(1.0,))))
    c = classify(_make(fn), cfg)
    assert c.improvement == 0.0
    assert c.label is Label.TRAPPED


def test_negative_improvement_when_worse():
    fn = _phases((SURGE[0], SLOW), (W2_START, dict(SLOW, ttft=(40.0,), wait=(1200.0,))))
    c = classify(_make(fn))
    assert c.improvement == pytest.approx(-1.0)
    assert c.label is Label.TRAPPED


# ---- every threshold is live ------------------------------------------------

def test_window_s_is_live():
    fn = _after(SURGE[0], SLOW, until=END - 300.0)
    assert classify(_make(fn)).label is Label.TRAPPED
    assert classify(_make(fn), ClassifierConfig(window_s=300.0)).label is Label.RECOVERING


def test_ttft_threshold_is_live():
    series = _make(_after(SURGE[0], dict(ttft=(20.0,), hit=0.3)))
    assert classify(series).label is Label.TRAPPED
    assert classify(series, ClassifierConfig(ttft_degraded_s=20.0)).label is Label.HEALTHY


def test_first_call_wait_threshold_is_live():
    series = _make(_after(SURGE[0], dict(wait=(600.0,), hit=0.3)))
    assert classify(series).label is Label.TRAPPED
    assert classify(series, ClassifierConfig(first_call_wait_degraded_s=600.0)).label is Label.HEALTHY


def test_never_started_threshold_is_live():
    series = _make(_after(SURGE[0], dict(never=30.0, hit=0.3)))
    assert classify(series).label is Label.TRAPPED
    assert classify(series, ClassifierConfig(never_started_degraded_fraction=0.31)).label is Label.HEALTHY


def test_improvement_min_fraction_is_live():
    fn = _phases((SURGE[0], SLOW), (W2_START, dict(SLOW, ttft=(15.0,), wait=(450.0,))))
    assert classify(_make(fn)).label is Label.RECOVERING
    assert classify(_make(fn), ClassifierConfig(improvement_min_fraction=0.3)).label is Label.TRAPPED


def test_improvement_metrics_is_live():
    # Only TTFT improves; restricting the rule to TTFT makes the run recovering.
    fn = _phases((SURGE[0], SLOW), (W2_START, dict(SLOW, ttft=(5.5,))))
    assert classify(_make(fn)).label is Label.TRAPPED
    cfg = ClassifierConfig(improvement_metrics=('median_ttft_s',))
    assert classify(_make(fn), cfg).label is Label.RECOVERING


def test_hit_rate_drop_min_is_live():
    series = _make(_after(SURGE[0], dict(SLOW, hit=0.75)))
    assert classify(series).label is Label.TRAPPED
    assert classify(series, ClassifierConfig(hit_rate_drop_min=0.2)).label is Label.OVERLOADED


def test_min_time_after_trigger_is_live():
    series = _make(TRAPPED_FN)
    assert classify(series, ClassifierConfig(min_time_after_trigger_s=4200.0)).label is Label.TRAPPED
    c = classify(series, ClassifierConfig(min_time_after_trigger_s=4201.0))
    assert c.label is Label.OVERLOADED and 'too early' in c.reason


def test_baseline_window_is_live():
    # Pre-trigger: hit 0.5 on [0, 1200), 0.9 on [1200, 1800); final windows at 0.75.
    fn = _phases((0.0, dict(GOOD, hit=0.5)), (1200.0, GOOD), (SURGE[0], dict(SLOW, hit=0.75)))
    default = classify(_make(fn))
    assert default.pre_trigger_hit_rate == pytest.approx(0.7)
    assert default.label is Label.OVERLOADED
    short = classify(_make(fn), ClassifierConfig(baseline_window_s=600.0))
    assert short.pre_trigger_hit_rate == pytest.approx(0.9)
    assert short.label is Label.TRAPPED


def test_baseline_window_clamped_at_run_start():
    series = _make(_after(600.0, SLOW), surge=(600.0, 1200.0))
    c = classify(series)
    assert c.pre_trigger_hit_rate == pytest.approx(0.9)
    assert c.label is Label.TRAPPED


# ---- undefined statistics and too-short runs --------------------------------

def test_all_statistics_undefined_never_raises():
    empty = dict(arrivals=0.0, never=0.0, departures=0.0, goodput=0.0, hit=None, ttft=(), wait=())
    c = classify(_make(lambda t: empty))
    assert c.label is Label.HEALTHY
    w = c.windows[-1]
    assert w.median_ttft_s is None and w.median_first_call_wait_s is None
    assert w.never_started_fraction is None and w.hit_rate is None
    assert c.pre_trigger_hit_rate is None


def test_zero_arrivals_with_degraded_ttft_is_handled():
    c = classify(_make(_after(SURGE[0], dict(SLOW, arrivals=0.0, never=0.0))))
    assert c.windows[-1].never_started_fraction is None
    assert c.label is Label.TRAPPED


def test_fewer_than_two_windows_raises():
    with pytest.raises(ValueError, match='run too short'):
        classify(_make(end_s=2000.0, surge=None))


def test_exactly_two_windows_is_enough():
    c = classify(_make(end_s=2400.0, surge=None))
    assert len(c.windows) == 2 and c.label is Label.HEALTHY


def test_final_window_without_full_bin_raises():
    with pytest.raises(ValueError, match='no full'):
        classify(_make(), ClassifierConfig(window_s=50.0))


def test_windows_tile_backwards_from_end():
    # 7500 s run: windows end at 7500, 6300, ... and the leftover [0, 300) is dropped.
    c = classify(_make(end_s=7500.0))
    spans = [(w.start_s, w.end_s) for w in c.windows]
    assert spans[-1] == (6300.0, 7500.0) and spans[-2] == (5100.0, 6300.0)
    assert spans[0] == (300.0, 1500.0)
    assert len(spans) == 6


# ---- result object, config, import hygiene ----------------------------------

def test_classification_is_frozen_and_carries_config():
    cfg = ClassifierConfig(hit_rate_drop_min=0.2)
    c = classify(_make(TRAPPED_FN), cfg)
    assert isinstance(c, Classification)
    assert c.config is cfg
    assert all(isinstance(w, WindowStats) for w in c.windows)
    assert [w.start_s for w in c.windows] == sorted(w.start_s for w in c.windows)
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.label = Label.HEALTHY


def test_default_config_values():
    cfg = ClassifierConfig()
    assert cfg.window_s == 1200.0
    assert cfg.ttft_degraded_s == 5.0
    assert cfg.first_call_wait_degraded_s == 300.0
    assert cfg.never_started_degraded_fraction == 0.25
    assert cfg.improvement_min_fraction == 0.25
    assert cfg.improvement_metrics == (
        'median_ttft_s', 'median_first_call_wait_s', 'never_started_fraction')
    assert cfg.hit_rate_drop_min == 0.10
    assert cfg.min_time_after_trigger_s == 2100.0
    assert cfg.baseline_window_s == 1200.0


@pytest.mark.parametrize('kwargs', [
    dict(window_s=0.0),
    dict(window_s=-1.0),
    dict(baseline_window_s=0.0),
    dict(ttft_degraded_s=-0.1),
    dict(first_call_wait_degraded_s=-1.0),
    dict(min_time_after_trigger_s=-1.0),
    dict(never_started_degraded_fraction=0.0),
    dict(never_started_degraded_fraction=1.1),
    dict(improvement_min_fraction=0.0),
    dict(improvement_min_fraction=1.5),
    dict(hit_rate_drop_min=0.0),
    dict(hit_rate_drop_min=1.01),
    dict(improvement_metrics=()),
    dict(improvement_metrics=['median_ttft_s']),
    dict(improvement_metrics=('hit_rate',)),
    dict(improvement_metrics=('median_ttft_s', 'median_ttft_s')),
])
def test_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        ClassifierConfig(**kwargs)


def test_classifier_cli_and_sweep_do_not_import_simulator():
    code = ('import sys, trapdoor.classifier, trapdoor.cli, trapdoor.sweep; '
            'sys.exit(1 if any(m.startswith("trapdoor.sim") for m in sys.modules) else 0)')
    assert subprocess.call([sys.executable, '-c', code]) == 0
