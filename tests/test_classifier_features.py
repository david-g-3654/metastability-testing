import pytest

from trapdoor.classifier.features import hit_rate, offered, sustain, window_bins
from trapdoor.series import RunSeries


def _series(offered_v, arrivals, goodput, hits, bin_s=60.0):
    n = len(arrivals)
    return RunSeries(
        bin_s=bin_s,
        t=tuple(i * bin_s for i in range(n)),
        offered_per_hour=tuple(offered_v),
        arrivals_per_hour=tuple(arrivals),
        goodput_per_hour=tuple(goodput),
        hit_rate=tuple(hits),
        working_set_tokens=(0.0,) * n,
        cache_capacity_tokens=1.0,
    )


S = _series(
    offered_v=[10, 20, 30, 40],
    arrivals=[10, 20, 0, 40],
    goodput=[5, 20, 0, 10],
    hits=[0.5, None, 0.9, 0.1],
)


def test_window_bins_edges():
    # Bins: [0,60) [60,120) [120,180) [180,240)
    assert window_bins(S, 0, 240) == [0, 1, 2, 3]
    assert window_bins(S, 60, 180) == [1, 2]
    # A bin that only partially overlaps is excluded at either edge.
    assert window_bins(S, 30, 180) == [1, 2]
    assert window_bins(S, 60, 179.9) == [1]
    # End is exclusive but a bin ending exactly at the window end is included.
    assert window_bins(S, 0, 60) == [0]
    assert window_bins(S, 0, 59) == []
    assert window_bins(S, 240, 1000) == []
    assert window_bins(S, 100, 50) == []


def test_sustain_is_ratio_of_sums():
    assert sustain(S, 0, 240) == pytest.approx(35 / 70)
    assert sustain(S, 0, 120) == pytest.approx(25 / 30)


def test_sustain_undefined():
    assert sustain(S, 120, 180) is None  # zero arrivals
    assert sustain(S, 1000, 2000) is None  # no bins


def test_hit_rate_unweighted_mean_ignores_none():
    assert hit_rate(S, 0, 240) == pytest.approx((0.5 + 0.9 + 0.1) / 3)
    assert hit_rate(S, 0, 120) == pytest.approx(0.5)


def test_hit_rate_undefined():
    assert hit_rate(S, 60, 120) is None  # only a None bin
    assert hit_rate(S, 500, 600) is None  # no bins


def test_offered_mean():
    assert offered(S, 0, 240) == pytest.approx(25.0)
    assert offered(S, 60, 180) == pytest.approx(25.0)
    assert offered(S, 300, 400) is None
