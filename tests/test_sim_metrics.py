import pytest

from trapdoor.series import RunSeries
from trapdoor.sim.metrics import BinRecorder


def _build(rec, n):
    return rec.build([0.0] * n, cache_capacity_tokens=1000.0)


def test_bin_edges_are_half_open():
    rec = BinRecorder(60.0, 3)
    for t in (0.0, 59.999, 60.0, 119.0, 179.999):
        rec.record_arrival(t)
    rec.record_arrival(180.0)  # == END, outside the run
    rec.record_arrival(-1.0)
    assert rec.arrivals == [2, 2, 1]
    s = _build(rec, 3)
    assert isinstance(s, RunSeries)
    assert s.t == (0.0, 60.0, 120.0)


def test_per_hour_scaling():
    rec = BinRecorder(60.0, 2)
    for _ in range(3):
        rec.record_arrival(10.0)
    rec.record_completion(70.0, 1.0)
    s = _build(rec, 2)
    assert s.arrivals_per_hour == (180.0, 0.0)
    assert s.goodput_per_hour == (0.0, 60.0)
    rec30 = BinRecorder(30.0, 1)
    rec30.record_arrival(1.0)
    assert _build(rec30, 1).arrivals_per_hour == (120.0,)


def test_hit_rate_is_token_weighted_and_none_for_empty_bins():
    rec = BinRecorder(60.0, 3)
    rec.record_call_start(1.0, 1000, 900)
    rec.record_call_start(2.0, 3000, 0)
    rec.record_call_start(130.0, 100, 100)
    s = _build(rec, 3)
    assert s.hit_rate[0] == pytest.approx(900 / 4000)
    assert s.hit_rate[1] is None
    assert s.hit_rate[2] == 1.0


def test_slowdown_limit_counting_is_inclusive():
    rec = BinRecorder(60.0, 1, slowdown_limit=4.0)
    rec.record_completion(5.0, 1.0)
    rec.record_completion(5.0, 4.0)
    rec.record_completion(5.0, 4.0001)
    rec.record_completion(5.0, 50.0)
    assert rec.completions == [4]
    assert rec.good == [2]
    s = _build(rec, 1)
    assert s.goodput_per_hour == (120.0,)
    assert s.slowdown_limit == 4.0


def test_completions_at_or_after_end_are_not_counted():
    rec = BinRecorder(60.0, 1)
    rec.record_completion(60.0, 1.0)
    assert _build(rec, 1).goodput_per_hour == (0.0,)


def test_working_set_and_metadata_pass_through():
    rec = BinRecorder(60.0, 2)
    rec.record_working_set(0, 123)
    rec.record_working_set(1, 456.5)
    s = rec.build([10.0, 20.0], 789.0, surge_start_s=60.0, surge_end_s=120.0,
                  scenario='x', seed=3)
    assert s.working_set_tokens == (123.0, 456.5)
    assert s.offered_per_hour == (10.0, 20.0)
    assert (s.surge_start_s, s.surge_end_s, s.scenario, s.seed) == (60.0, 120.0, 'x', 3)
    assert s.cache_capacity_tokens == 789.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        BinRecorder(0.0, 1)
    with pytest.raises(ValueError):
        BinRecorder(60.0, 0)
    rec = BinRecorder(60.0, 1)
    with pytest.raises(ValueError):
        rec.record_call_start(1.0, 10, 11)
    with pytest.raises(ValueError):
        rec.build([1.0, 2.0], 10.0)  # offered length mismatch rejected by RunSeries
