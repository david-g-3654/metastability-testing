import pytest

from trapdoor.classifier import ClassifierConfig, WindowStats
from trapdoor.classifier.features import (at_least, above, degraded_criteria, hit_rate, median,
                                          metric_degraded, window_bins, window_stats)
from trapdoor.series import RunSeries

CFG = ClassifierConfig()


def _series(arrivals, never, departures, goodput, hits, ttft, waits, bin_s=60.0):
    n = len(arrivals)
    return RunSeries(
        bin_s=bin_s,
        t=tuple(i * bin_s for i in range(n)),
        offered_per_hour=(10.0,) * n,
        arrivals_per_hour=tuple(arrivals),
        never_started_per_hour=tuple(never),
        departures_per_hour=tuple(departures),
        goodput_per_hour=tuple(goodput),
        removed_per_hour=(0.0,) * n,
        hit_rate=tuple(hits),
        ttft_s=tuple(ttft),
        first_call_wait_s=tuple(waits),
        working_set_tokens=(0.0,) * n,
        cache_capacity_tokens=1.0,
    )


S = _series(
    arrivals=[10, 20, 0, 40],
    never=[5, 0, 0, 10],
    departures=[8, 20, 4, 0],
    goodput=[5, 20, 0, 3],
    hits=[0.5, None, 0.9, 0.1],
    ttft=[(1.0, 2.0), (), (10.0,), (100.0, 3.0, 4.0)],
    waits=[(0.1,), (), (), (400.0,)],
)


def test_window_bins_edges():
    # Bins: [0,60) [60,120) [120,180) [180,240)
    assert window_bins(S, 0, 240) == [0, 1, 2, 3]
    assert window_bins(S, 60, 180) == [1, 2]
    assert window_bins(S, 30, 180) == [1, 2]
    assert window_bins(S, 60, 179.9) == [1]
    assert window_bins(S, 0, 60) == [0]
    assert window_bins(S, 0, 59) == []
    assert window_bins(S, 240, 1000) == []
    assert window_bins(S, 100, 50) == []


def test_median_handles_empty_odd_and_even():
    assert median(()) is None
    assert median((3.0, 1.0, 2.0)) == 2.0
    assert median((1.0, 2.0, 3.0, 10.0)) == 2.5


def test_hit_rate_unweighted_mean_ignores_none():
    assert hit_rate(S, 0, 240) == pytest.approx((0.5 + 0.9 + 0.1) / 3)
    assert hit_rate(S, 60, 120) is None
    assert hit_rate(S, 500, 600) is None


def test_window_stats_concatenates_samples_for_medians():
    w = window_stats(S, 0, 240, CFG)
    # Concatenated TTFT samples: 1, 2, 10, 100, 3, 4 -> median 3.5 (not a median of medians).
    assert w.median_ttft_s == pytest.approx(3.5)
    assert w.median_first_call_wait_s == pytest.approx((0.1 + 400.0) / 2)
    assert w.never_started_fraction == pytest.approx(15 / 70)
    assert w.arrivals_per_hour == pytest.approx(70 / 4)
    assert w.departures_per_hour == pytest.approx(32 / 4)
    assert w.goodput_per_hour == pytest.approx(28 / 4)
    assert (w.start_s, w.end_s) == (0, 240)
    assert w.degraded is False


def test_window_stats_degraded_flags():
    last = window_stats(S, 180, 240, CFG)
    assert last.median_ttft_s == 4.0
    assert last.median_first_call_wait_s == 400.0
    assert last.degraded is True
    first = window_stats(S, 0, 60, CFG)
    assert first.never_started_fraction == pytest.approx(0.5)
    assert first.degraded is True


def test_window_stats_undefined_values():
    w = window_stats(S, 60, 180, CFG)  # bins 1 and 2: no waits, hit None in bin 1
    assert w.median_first_call_wait_s is None
    assert w.median_ttft_s == 10.0
    assert w.hit_rate == pytest.approx(0.9)
    zero = window_stats(S, 120, 180, CFG)
    assert zero.never_started_fraction is None  # zero arrivals
    assert zero.degraded is True  # TTFT 10 s still counts


def test_window_without_bins_is_all_undefined_and_not_degraded():
    w = window_stats(S, 1000, 2000, CFG)
    assert isinstance(w, WindowStats)
    assert w.median_ttft_s is None and w.median_first_call_wait_s is None
    assert w.never_started_fraction is None and w.hit_rate is None
    assert (w.arrivals_per_hour, w.departures_per_hour, w.goodput_per_hour) == (0.0, 0.0, 0.0)
    assert w.degraded is False


def test_comparisons():
    assert above(5.01, 5.0) and not above(5.0, 5.0) and not above(None, 5.0)
    assert at_least(0.25, 0.25) and not at_least(0.24, 0.25) and not at_least(None, 0.0)
    assert at_least(0.9 - 0.8, 0.10)  # float noise does not defeat an inclusive bound


def test_metric_degraded_and_unknown_metric():
    assert metric_degraded('median_ttft_s', 5.5, CFG)
    assert not metric_degraded('median_first_call_wait_s', 300.0, CFG)
    assert metric_degraded('never_started_fraction', 0.25, CFG)
    assert not metric_degraded('never_started_fraction', None, CFG)
    with pytest.raises(ValueError, match='unknown window metric'):
        metric_degraded('hit_rate', 0.1, CFG)


def test_degraded_criteria_lists_each_met_criterion():
    w = window_stats(S, 0, 60, CFG)
    assert degraded_criteria(w, CFG) == ['never-started fraction 0.500 >= 0.25']
    assert degraded_criteria(window_stats(S, 60, 120, CFG), CFG) == []
