import dataclasses

import pytest

from trapdoor.series import Label, RunSeries, cohort_counts, cohort_goodput

PER_BIN_FIELDS = (
    'offered_per_hour', 'arrivals_per_hour', 'never_started_per_hour', 'departures_per_hour',
    'goodput_per_hour', 'removed_per_hour', 'hit_rate', 'ttft_s', 'first_call_wait_s',
    'working_set_tokens',
)


def _series(n=3, bin_s=60.0, **overrides):
    kwargs = dict(
        bin_s=bin_s,
        t=tuple(i * bin_s for i in range(n)),
        offered_per_hour=(10.0,) * n,
        arrivals_per_hour=(10.0,) * n,
        never_started_per_hour=(0.0,) * n,
        departures_per_hour=(10.0,) * n,
        goodput_per_hour=(9.0,) * n,
        removed_per_hour=(0.0,) * n,
        hit_rate=(0.9,) * n,
        ttft_s=((0.5, 0.7),) * n,
        first_call_wait_s=((0.1,),) * n,
        working_set_tokens=(100.0,) * n,
        cache_capacity_tokens=1000.0,
    )
    kwargs.update(overrides)
    return RunSeries(**kwargs)


def test_valid_series_defaults_and_duration():
    s = _series(n=5, bin_s=60.0)
    assert s.duration_s == 300.0
    assert s.surge_start_s is None and s.surge_end_s is None
    assert s.slowdown_limit == 4.0
    assert s.itl_slo_s == 0.05
    assert s.itl_ok_fraction_min == 0.95
    assert s.reference_rate_per_hour is None
    assert s.kill_surge_sessions_at_s is None
    assert s.scenario == '' and s.seed is None
    assert s.departures_by_arrival_per_hour is None and s.goodput_by_arrival_per_hour is None


def test_series_is_frozen():
    s = _series()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.bin_s = 30.0


def test_series_equality_is_value_based():
    assert _series() == _series()
    assert _series() != _series(seed=1)


def test_empty_series_rejected():
    with pytest.raises(ValueError, match='at least one bin'):
        _series(n=0)


@pytest.mark.parametrize('bin_s', [0.0, -60.0])
def test_bad_bin_s_rejected(bin_s):
    with pytest.raises(ValueError, match='bin_s'):
        _series(n=2, t=(0.0, 60.0), bin_s=bin_s)


@pytest.mark.parametrize('field', PER_BIN_FIELDS)
def test_length_mismatch_rejected(field):
    short = ((1.0,), (2.0,)) if field in ('ttft_s', 'first_call_wait_s') else (1.0, 2.0)
    with pytest.raises(ValueError, match=field):
        _series(n=3, **{field: short})


@pytest.mark.parametrize('field', ['ttft_s', 'first_call_wait_s'])
def test_sample_bins_must_be_tuples(field):
    with pytest.raises(ValueError, match=field):
        _series(n=2, **{field: ((1.0,), [2.0])})


def test_empty_sample_bins_and_none_hit_rate_allowed():
    s = _series(n=2, ttft_s=((), ()), first_call_wait_s=((), ()), hit_rate=(None, 0.3))
    assert s.ttft_s == ((), ())
    assert s.hit_rate == (None, 0.3)


def test_half_set_surge_rejected():
    with pytest.raises(ValueError, match='both'):
        _series(surge_start_s=60.0)
    with pytest.raises(ValueError, match='both'):
        _series(surge_end_s=60.0)


@pytest.mark.parametrize('start,end', [(120.0, 60.0), (60.0, 60.0), (-1.0, 60.0)])
def test_inverted_or_negative_surge_rejected(start, end):
    with pytest.raises(ValueError, match='surge window'):
        _series(surge_start_s=start, surge_end_s=end)


def test_valid_surge_accepted():
    s = _series(surge_start_s=0.0, surge_end_s=60.0)
    assert (s.surge_start_s, s.surge_end_s) == (0.0, 60.0)


@pytest.mark.parametrize('rate', [0.0, -5.0])
def test_non_positive_reference_rate_rejected(rate):
    with pytest.raises(ValueError, match='reference_rate_per_hour'):
        _series(reference_rate_per_hour=rate)


def test_positive_reference_rate_accepted():
    assert _series(reference_rate_per_hour=120.0).reference_rate_per_hour == 120.0


def test_kill_needs_surge():
    with pytest.raises(ValueError, match='kill_surge_sessions_at_s'):
        _series(kill_surge_sessions_at_s=100.0)


def test_kill_must_not_precede_surge_end():
    with pytest.raises(ValueError, match='kill_surge_sessions_at_s'):
        _series(surge_start_s=0.0, surge_end_s=60.0, kill_surge_sessions_at_s=59.0)


def test_kill_at_surge_end_accepted():
    s = _series(surge_start_s=0.0, surge_end_s=60.0, kill_surge_sessions_at_s=60.0)
    assert s.kill_surge_sessions_at_s == 60.0


def test_label_values():
    assert [label.value for label in Label] == ['healthy', 'recovering', 'overloaded', 'trapped']
    assert Label('trapped') is Label.TRAPPED
    assert Label.HEALTHY == 'healthy'


@pytest.mark.parametrize('field', ('departures_by_arrival_per_hour', 'goodput_by_arrival_per_hour'))
def test_cohort_length_mismatch_rejected(field):
    with pytest.raises(ValueError):
        _series(n=3, **{field: (1.0, 2.0)})


def test_cohort_goodput_counts_whole_bins_in_the_window():
    s = _series(n=4, bin_s=60.0, goodput_by_arrival_per_hour=(60.0, 120.0, 180.0, 240.0))
    assert cohort_goodput(s, 60.0, 180.0) == pytest.approx(2.0 + 3.0)
    assert cohort_goodput(s, 30.0, 180.0) == pytest.approx(2.0 + 3.0)  # bin 0 is cut: left out
    assert cohort_goodput(s, 0.0, 240.0) == pytest.approx(10.0)


def test_cohort_goodput_needs_cohorts_and_a_window():
    with pytest.raises(ValueError):
        cohort_goodput(_series(), 0.0, 60.0)
    s = _series(goodput_by_arrival_per_hour=(0.0,) * 3)
    with pytest.raises(ValueError):
        cohort_goodput(s, 60.0, 60.0)


def test_cohort_counts_sums_arrivals_completions_and_good():
    s = _series(n=3, arrivals_per_hour=(60.0, 120.0, 60.0),
                departures_by_arrival_per_hour=(60.0, 60.0, 0.0),
                goodput_by_arrival_per_hour=(0.0, 60.0, 0.0))
    assert cohort_counts(s, 0.0, 180.0) == pytest.approx(
        {'arrivals': 4.0, 'completed': 2.0, 'good': 1.0})
    with pytest.raises(ValueError):
        cohort_counts(_series(), 0.0, 60.0)
