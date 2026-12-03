import dataclasses

import pytest

from trapdoor.classifier import Classification, ClassifierConfig, Label, classify
from trapdoor.series import RunSeries

BIN = 60.0
SURGE = (1800.0, 2400.0)
END = 7200.0


def _make(segments, end_s=END, surge=SURGE, bin_s=BIN):
    """Build a synthetic RunSeries from piecewise-constant segments.

    segments: list of (until_s, offered_per_hour, sustain_ratio, hit_rate); each bin
    takes the first segment with t < until_s. Arrivals equal the offered rate and
    goodput = arrivals * sustain_ratio, so window sustain equals the ratio.
    """
    n = int(round(end_s / bin_s))
    t, off, arr, good, hits = [], [], [], [], []
    for i in range(n):
        ti = i * bin_s
        for until, o, s, h in segments:
            if ti < until:
                break
        else:
            raise AssertionError('segments do not cover t=%s' % ti)
        t.append(ti)
        off.append(float(o))
        arr.append(float(o))
        good.append(o * s)
        hits.append(h)
    start, stop = surge if surge is not None else (None, None)
    return RunSeries(
        bin_s=bin_s, t=tuple(t), offered_per_hour=tuple(off), arrivals_per_hour=tuple(arr),
        goodput_per_hour=tuple(good), hit_rate=tuple(hits),
        working_set_tokens=(1000.0,) * n, cache_capacity_tokens=1000.0,
        surge_start_s=start, surge_end_s=stop,
    )


def _surged(post, base=(100, 1.0, 0.95), surge_phase=(300, 0.3, 0.4), end_s=END):
    """Baseline until surge start, surge phase, then the given post-surge segments."""
    return _make([(SURGE[0],) + base, (SURGE[1],) + surge_phase] + list(post), end_s=end_s)


# ---- no-surge rule ----------------------------------------------------------

def test_no_surge_healthy():
    c = classify(_make([(END, 100, 0.97, 0.9)], surge=None))
    assert c.label is Label.HEALTHY
    assert c.baseline_sustain is None and c.time_to_recover_s is None
    assert c.tail_sustain == pytest.approx(0.97)
    assert 'no surge' in c.reason


@pytest.mark.parametrize('sustain_ratio,hit', [(0.3, 0.9), (0.97, 0.2), (0.3, 0.2)])
def test_no_surge_unhealthy_is_overloaded_never_trapped(sustain_ratio, hit):
    c = classify(_make([(END, 100, sustain_ratio, hit)], surge=None))
    assert c.label is Label.OVERLOADED


def test_no_surge_zero_tail_arrivals_counts_as_not_ok():
    c = classify(_make([(END - 900, 100, 1.0, 0.9), (END, 0, 0.0, None)], surge=None))
    assert c.label is Label.OVERLOADED
    assert c.tail_sustain is None and c.tail_hit_rate is None
    assert 'undefined' in c.reason


# ---- surge rules ------------------------------------------------------------

def test_trapped_blueprint_like_collapse():
    # Hit rate 0.95 -> 0.27 and ~88% goodput loss at the baseline offered rate.
    c = classify(_surged([(END, 100, 0.12, 0.27)]))
    assert c.label is Label.TRAPPED
    assert c.baseline_sustain == pytest.approx(1.0)
    assert c.baseline_hit_rate == pytest.approx(0.95)
    assert c.tail_sustain == pytest.approx(0.12)
    assert c.tail_hit_rate == pytest.approx(0.27)
    assert c.time_to_recover_s is None
    assert 'trapped' in c.reason


def test_unhealthy_baseline_is_overloaded():
    c = classify(_surged([(END, 100, 0.1, 0.2)], base=(100, 0.6, 0.95)))
    assert c.label is Label.OVERLOADED
    assert 'baseline' in c.reason
    c = classify(_surged([(END, 100, 0.1, 0.2)], base=(100, 1.0, 0.4)))
    assert c.label is Label.OVERLOADED


def test_higher_tail_load_is_overloaded_not_trapped():
    c = classify(_surged([(END, 150, 0.12, 0.27)]))
    assert c.label is Label.OVERLOADED
    assert 'offered load' in c.reason


def test_immediate_recovery_is_healthy_with_zero_delay():
    c = classify(_surged([(END, 100, 1.0, 0.95)]))
    assert c.label is Label.HEALTHY
    assert c.time_to_recover_s == 0.0


def test_known_delay_recovery():
    # Fully broken (sustain 0, hit 0) for 1200 s after the surge, then baseline again.
    # A 15-bin window is ok once it holds at most 3 broken bins (12/15 = 0.8), so the
    # first ok window starts at 3600 - 3*60 = 3420 s, i.e. 1020 s after surge end.
    series = _surged([(3600.0, 100, 0.0, 0.0), (END, 100, 1.0, 0.95)])
    c = classify(series)
    assert c.label is Label.RECOVERING
    assert c.time_to_recover_s == pytest.approx(1020.0)
    assert '1020' in c.reason


def test_healthy_grace_is_live():
    series = _surged([(3600.0, 100, 0.0, 0.0), (END, 100, 1.0, 0.95)])
    assert classify(series, ClassifierConfig(healthy_grace_s=1020.0)).label is Label.HEALTHY
    assert classify(series, ClassifierConfig(healthy_grace_s=1019.0)).label is Label.RECOVERING


def test_recovery_time_uses_final_all_ok_run():
    # ok right after the surge, then a relapse, then recovered from ~5400 s.
    series = _surged([
        (3600.0, 100, 1.0, 0.95),
        (4800.0, 100, 0.0, 0.0),
        (END, 100, 1.0, 0.95),
    ])
    c = classify(series)
    assert c.label is Label.RECOVERING
    # Last broken bin starts at 4740; first ok window holds <= 3 broken bins -> starts at 4620.
    assert c.time_to_recover_s == pytest.approx(4620.0 - SURGE[1])


def test_partial_tail_degradation_is_recovering_without_time():
    # Tail sustain 0.6 * S0: not recovered (< 0.8) and not trapped (>= 0.5).
    c = classify(_surged([(END, 100, 0.6, 0.5)]))
    assert c.label is Label.RECOVERING
    assert c.time_to_recover_s is None
    assert 'not deep enough' in c.reason


def test_trapped_needs_both_goodput_and_hit_rate_collapse():
    # Goodput collapsed but hit rate only dropped to 0.7*H0 (>= 0.6*H0): not trapped.
    c = classify(_surged([(END, 100, 0.1, 0.95 * 0.7)]))
    assert c.label is Label.RECOVERING
    # Hit rate collapsed but goodput only at 0.6*S0: not trapped.
    c = classify(_surged([(END, 100, 0.6, 0.1)]))
    assert c.label is Label.RECOVERING


def test_undefined_tail_hit_rate_is_never_trapped():
    c = classify(_surged([(END, 100, 0.0, None)]))
    assert c.label is Label.RECOVERING
    assert c.tail_hit_rate is None


def test_window_not_multiple_of_bin_uses_tail_as_last_window():
    cfg = ClassifierConfig(window_s=930.0)
    assert classify(_surged([(END, 100, 0.12, 0.27)]), cfg).label is Label.TRAPPED
    c = classify(_surged([(END, 100, 1.0, 0.95)]), cfg)
    assert c.label is Label.HEALTHY and c.time_to_recover_s == 0.0


def test_classification_is_frozen_and_carries_config():
    cfg = ClassifierConfig(load_tolerance=0.2)
    c = classify(_surged([(END, 100, 0.12, 0.27)]), cfg)
    assert isinstance(c, Classification)
    assert c.config is cfg
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.label = Label.HEALTHY


# ---- SEAM 5 bounds map to the matching label under defaults ----------------

def test_seam5_healthy_bound():
    assert classify(_make([(END, 100, 0.9, 0.75)], surge=None)).label is Label.HEALTHY


def test_seam5_overloaded_bound():
    assert classify(_make([(END, 300, 0.5, 0.75)], surge=None)).label is Label.OVERLOADED


def test_seam5_trapped_bound():
    s0, h0 = 0.9, 0.75
    series = _surged([(END, 100, 0.25 * s0, 0.45 * h0)], base=(100, s0, h0))
    assert classify(series).label is Label.TRAPPED


@pytest.mark.parametrize('post1', [(0.6 * 0.9, 0.75), (0.9, 0.6 * 0.75)])
def test_seam5_recovering_bound(post1):
    s0, h0 = 0.9, 0.75
    series = _surged(
        [(SURGE[1] + 900, 100) + post1, (END, 100, 0.9 * s0, 0.9 * h0)],
        base=(100, s0, h0),
    )
    c = classify(series)
    assert c.label is Label.RECOVERING
    assert c.time_to_recover_s is not None and c.time_to_recover_s > 0


# ---- thresholds are live ----------------------------------------------------

def test_goodput_trapped_fraction_is_live():
    series = _surged([(END, 100, 0.12, 0.27)])
    assert classify(series).label is Label.TRAPPED
    cfg = ClassifierConfig(goodput_trapped_fraction=0.1)
    assert classify(series, cfg).label is Label.RECOVERING


def test_hit_rate_trapped_fraction_is_live():
    series = _surged([(END, 100, 0.12, 0.27)])
    cfg = ClassifierConfig(hit_rate_trapped_fraction=0.2)
    assert classify(series, cfg).label is Label.RECOVERING


def test_recovered_fractions_are_live():
    series = _surged([(END, 100, 0.6, 0.95)])
    assert classify(series).label is Label.RECOVERING
    cfg = ClassifierConfig(goodput_recovered_fraction=0.55, goodput_trapped_fraction=0.5)
    assert classify(series, cfg).label is Label.HEALTHY
    series = _surged([(END, 100, 1.0, 0.6)])
    cfg = ClassifierConfig(hit_rate_recovered_fraction=0.6)
    assert classify(series, cfg).label is Label.HEALTHY


def test_baseline_minimums_are_live():
    series = _make([(END, 100, 0.9, 0.75)], surge=None)
    assert classify(series, ClassifierConfig(baseline_sustain_min=0.95)).label is Label.OVERLOADED
    assert classify(series, ClassifierConfig(baseline_hit_rate_min=0.8)).label is Label.OVERLOADED
    surged = _surged([(END, 100, 0.12, 0.27)])
    assert classify(surged, ClassifierConfig(baseline_sustain_min=1.0)).label is Label.TRAPPED
    assert classify(surged, ClassifierConfig(baseline_hit_rate_min=0.96)).label is Label.OVERLOADED


def test_load_tolerance_is_live():
    series = _surged([(END, 105, 0.12, 0.27)])
    assert classify(series).label is Label.TRAPPED
    assert classify(series, ClassifierConfig(load_tolerance=0.01)).label is Label.OVERLOADED


def test_warmup_is_live():
    # Bad first 600 s: excluded by the default warm-up, included with warmup_s=0.
    series = _make([
        (600.0, 100, 0.0, 0.0), (SURGE[0], 100, 1.0, 0.95),
        (SURGE[1], 300, 0.3, 0.4), (END, 100, 0.12, 0.27),
    ])
    assert classify(series).label is Label.TRAPPED
    assert classify(series, ClassifierConfig(warmup_s=0.0)).label is Label.OVERLOADED


# ---- too short / undefined baseline / invalid config ----------------------

def test_tail_without_bins_raises():
    series = _make([(600.0, 100, 1.0, 0.9)], end_s=600.0, surge=None)
    with pytest.raises(ValueError, match='tail window'):
        classify(series, ClassifierConfig(window_s=30.0))


def test_baseline_without_bins_raises():
    series = _make([(END, 100, 1.0, 0.9)], surge=(600.0, 1200.0))
    with pytest.raises(ValueError, match='baseline window'):
        classify(series)


def test_no_post_surge_window_raises():
    series = _make([(END, 100, 1.0, 0.9)], surge=(1800.0, END - 600.0))
    with pytest.raises(ValueError, match='surge end'):
        classify(series)


def test_undefined_baseline_raises():
    series = _surged([(END, 100, 0.12, 0.27)], base=(0, 0.0, None))
    with pytest.raises(ValueError, match='undefined'):
        classify(series)


@pytest.mark.parametrize('kwargs', [
    dict(window_s=0.0),
    dict(window_s=-1.0),
    dict(warmup_s=-1.0),
    dict(baseline_sustain_min=0.0),
    dict(baseline_hit_rate_min=1.5),
    dict(goodput_recovered_fraction=0.0),
    dict(hit_rate_recovered_fraction=1.01),
    dict(goodput_trapped_fraction=-0.1),
    dict(hit_rate_trapped_fraction=0.0),
    dict(goodput_trapped_fraction=0.9),
    dict(hit_rate_trapped_fraction=0.9),
    dict(load_tolerance=-0.01),
    dict(healthy_grace_s=-1.0),
])
def test_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        ClassifierConfig(**kwargs)


def test_default_config_values():
    cfg = ClassifierConfig()
    assert (cfg.warmup_s, cfg.window_s) == (600.0, 900.0)
    assert (cfg.baseline_sustain_min, cfg.baseline_hit_rate_min) == (0.8, 0.5)
    assert (cfg.goodput_recovered_fraction, cfg.hit_rate_recovered_fraction) == (0.8, 0.8)
    assert (cfg.goodput_trapped_fraction, cfg.hit_rate_trapped_fraction) == (0.5, 0.6)
    assert (cfg.load_tolerance, cfg.healthy_grace_s) == (0.1, 0.0)


def test_classifier_does_not_import_simulator():
    import subprocess
    import sys
    code = ('import sys, trapdoor.classifier, trapdoor.cli; '
            'sys.exit(1 if any(m.startswith("trapdoor.sim") for m in sys.modules) else 0)')
    assert subprocess.call([sys.executable, '-c', code]) == 0
