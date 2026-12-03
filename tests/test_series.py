import dataclasses

import pytest

from trapdoor.series import Label, RunSeries


def _series(n=3, bin_s=60.0, **overrides):
    kwargs = dict(
        bin_s=bin_s,
        t=tuple(i * bin_s for i in range(n)),
        offered_per_hour=(10.0,) * n,
        arrivals_per_hour=(10.0,) * n,
        goodput_per_hour=(9.0,) * n,
        hit_rate=(0.9,) * n,
        working_set_tokens=(100.0,) * n,
        cache_capacity_tokens=1000.0,
    )
    kwargs.update(overrides)
    return RunSeries(**kwargs)


def test_valid_series_and_duration():
    s = _series(n=5, bin_s=60.0)
    assert s.duration_s == 300.0
    assert s.surge_start_s is None and s.surge_end_s is None
    assert s.slowdown_limit == 4.0
    assert s.scenario == '' and s.seed is None


def test_series_is_frozen():
    s = _series()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.bin_s = 30.0


def test_empty_series_rejected():
    with pytest.raises(ValueError, match='at least one bin'):
        _series(n=0)


@pytest.mark.parametrize('bin_s', [0.0, -60.0])
def test_bad_bin_s_rejected(bin_s):
    with pytest.raises(ValueError, match='bin_s'):
        _series(n=2, t=(0.0, 60.0), bin_s=bin_s)


@pytest.mark.parametrize('field', [
    'offered_per_hour', 'arrivals_per_hour', 'goodput_per_hour', 'hit_rate', 'working_set_tokens',
])
def test_length_mismatch_rejected(field):
    with pytest.raises(ValueError, match=field):
        _series(n=3, **{field: (1.0, 2.0)})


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


def test_label_values():
    assert [label.value for label in Label] == ['healthy', 'recovering', 'overloaded', 'trapped']
    assert Label('trapped') is Label.TRAPPED
    assert Label.HEALTHY == 'healthy'
