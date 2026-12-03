import pytest

from trapdoor.series import RunSeries
from trapdoor.sim.metrics import BinRecorder


def _rec(**kw):
    return BinRecorder(60.0, 3, **kw)


def _build(rec, **kw):
    return rec.build([3600.0] * rec.n_bins, 1000.0, **kw)


def test_bin_index_bounds():
    rec = _rec()
    assert rec.bin_index(0.0) == 0
    assert rec.bin_index(59.999) == 0
    assert rec.bin_index(60.0) == 1
    assert rec.bin_index(179.9) == 2
    assert rec.bin_index(180.0) is None
    assert rec.bin_index(-0.1) is None
    assert rec.bin_end(1) == 120.0


def test_counts_scale_to_per_hour_and_out_of_range_is_ignored():
    rec = _rec()
    rec.record_arrival(10.0)
    rec.record_arrival(70.0)
    rec.record_arrival(500.0)  # past the run: ignored
    rec.record_removed(130.0)
    rec.record_never_started(10.0)
    s = _build(rec)
    assert s.arrivals_per_hour == (60.0, 60.0, 0.0)
    assert s.removed_per_hour == (0.0, 0.0, 60.0)
    assert s.never_started_per_hour == (60.0, 0.0, 0.0)


def test_departure_is_goodput_only_if_both_slos_hold():
    rec = _rec(slowdown_limit=4.0, itl_ok_fraction_min=0.95)
    rec.record_departure(5.0, 4.0, 0.95)    # both exactly at the limit: good
    rec.record_departure(65.0, 4.01, 1.0)   # too slow
    rec.record_departure(70.0, 1.0, 0.94)   # too many slow decode steps
    rec.record_departure(130.0, 1.0, 1.0)
    s = _build(rec)
    assert s.departures_per_hour == (60.0, 120.0, 60.0)
    assert s.goodput_per_hour == (60.0, 0.0, 60.0)
    # No arrival times given: no cohort counts.
    assert s.departures_by_arrival_per_hour == (0.0, 0.0, 0.0)


def test_departure_is_charged_to_its_arrival_cohort():
    rec = _rec(slowdown_limit=4.0, itl_ok_fraction_min=0.95)
    rec.record_departure(130.0, 1.0, 1.0, arrival_time=5.0)   # good, arrived in bin 0
    rec.record_departure(140.0, 5.0, 1.0, arrival_time=10.0)  # too slow, arrived in bin 0
    rec.record_departure(150.0, 1.0, 1.0, arrival_time=70.0)  # good, arrived in bin 1
    rec.record_departure(500.0, 1.0, 1.0, arrival_time=80.0)  # departs after the run: cohort only
    s = _build(rec)
    assert s.departures_per_hour == (0.0, 0.0, 180.0)
    assert s.goodput_per_hour == (0.0, 0.0, 120.0)
    assert s.departures_by_arrival_per_hour == (120.0, 120.0, 0.0)
    assert s.goodput_by_arrival_per_hour == (60.0, 120.0, 0.0)


def test_hit_rate_is_token_weighted_and_none_without_calls():
    rec = _rec()
    rec.record_call_start(1.0, 100, 90)
    rec.record_call_start(2.0, 300, 30)
    rec.record_call_start(61.0, 10, 0)
    s = _build(rec)
    assert s.hit_rate[0] == pytest.approx(120.0 / 400.0)
    assert s.hit_rate[1] == 0.0
    assert s.hit_rate[2] is None


def test_call_start_rejects_impossible_cache_counts():
    rec = _rec()
    with pytest.raises(ValueError):
        rec.record_call_start(1.0, 10, 11)
    with pytest.raises(ValueError):
        rec.record_call_start(1.0, 10, -1)


def test_samples_go_to_their_bins_as_tuples():
    rec = _rec()
    rec.record_ttft(61.0, 3.5)
    rec.record_ttft(62.0, 7.0)
    rec.record_ttft(999.0, 1.0)  # first token after the run: dropped
    rec.record_first_call_wait(10.0, 0.0)
    s = _build(rec)
    assert s.ttft_s == ((), (3.5, 7.0), ())
    assert s.first_call_wait_s == ((0.0,), (), ())
    with pytest.raises(ValueError):
        rec.record_ttft(1.0, -0.1)
    with pytest.raises(ValueError):
        rec.record_first_call_wait(1.0, -0.1)


def test_build_copies_metadata():
    rec = _rec(slowdown_limit=3.0, itl_slo_s=0.04, itl_ok_fraction_min=0.9)
    rec.record_working_set(2, 123)
    s = _build(rec, surge_start_s=60, surge_end_s=120, reference_rate_per_hour=720.0,
               kill_surge_sessions_at_s=120, scenario='x', seed=4)
    assert isinstance(s, RunSeries)
    assert s.t == (0.0, 60.0, 120.0)
    assert s.working_set_tokens == (0.0, 0.0, 123.0)
    assert (s.surge_start_s, s.surge_end_s, s.kill_surge_sessions_at_s) == (60.0, 120.0, 120.0)
    assert (s.slowdown_limit, s.itl_slo_s, s.itl_ok_fraction_min) == (3.0, 0.04, 0.9)
    assert s.reference_rate_per_hour == 720.0
    assert (s.scenario, s.seed) == ('x', 4)


@pytest.mark.parametrize('args', [(0.0, 3), (60.0, 0)])
def test_invalid_recorder_raises(args):
    with pytest.raises(ValueError):
        BinRecorder(*args)
