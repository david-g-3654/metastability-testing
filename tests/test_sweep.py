import math

import pytest

from trapdoor.classifier import ClassifierConfig
from trapdoor.series import Label, RunSeries
from trapdoor.sweep import (DEFAULT_SCENARIOS, PresetSummary, format_table, run_sweep,
                            summarise, to_json, wilson_interval)


def _series(slow, surge=True):
    n = 120
    t = tuple(i * 60.0 for i in range(n))
    bad = [slow and ti >= 1800.0 for ti in t]
    return RunSeries(
        bin_s=60.0, t=t, offered_per_hour=(100.0,) * n, arrivals_per_hour=(100.0,) * n,
        never_started_per_hour=(0.0,) * n, departures_per_hour=(100.0,) * n,
        goodput_per_hour=(100.0,) * n, removed_per_hour=(0.0,) * n,
        hit_rate=tuple(0.3 if b else 0.9 for b in bad),
        ttft_s=tuple((20.0,) if b else (1.0,) for b in bad),
        first_call_wait_s=((0.5,),) * n,
        working_set_tokens=(0.0,) * n, cache_capacity_tokens=1.0,
        surge_start_s=1800.0 if surge else None, surge_end_s=2400.0 if surge else None,
    )


def fake_runner(name, seed):
    # 'mixed' is trapped on even seeds and healthy on odd ones.
    if name == 'trapped':
        return _series(True)
    if name == 'healthy':
        return _series(False)
    if name == 'mixed':
        return _series(seed % 2 == 0)
    if name == 'nosurge':
        return _series(True, surge=False)
    raise ValueError('unknown scenario %r' % (name,))


# ---- Wilson interval --------------------------------------------------------

def test_wilson_k_zero():
    lo, hi = wilson_interval(0, 50)
    z2 = 1.959963984540054 ** 2
    assert lo == 0.0
    assert hi == pytest.approx(z2 / (50 + z2))
    assert hi == pytest.approx(0.0714, abs=1e-4)


def test_wilson_k_equals_n():
    lo, hi = wilson_interval(50, 50)
    assert hi == 1.0
    assert lo == pytest.approx(1 - 0.0714, abs=1e-4)
    assert lo == pytest.approx(1 - wilson_interval(0, 50)[1])


def test_wilson_mid_value():
    # Textbook value: 5 of 10 -> [0.2366, 0.7634].
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = wilson_interval(20, 50)
    assert lo == pytest.approx(0.2761, abs=1e-4)
    assert hi == pytest.approx(0.5382, abs=1e-4)


def test_wilson_contains_point_estimate():
    for k in range(0, 11):
        lo, hi = wilson_interval(k, 10)
        assert 0.0 <= lo <= k / 10 <= hi <= 1.0


@pytest.mark.parametrize('k,n', [(0, 0), (1, 0), (-1, 5), (6, 5)])
def test_wilson_rejects_bad_input(k, n):
    with pytest.raises(ValueError):
        wilson_interval(k, n)


# ---- sweep logic ------------------------------------------------------------

def test_run_sweep_counts_labels_per_preset():
    out = run_sweep(4, ('trapped', 'healthy', 'mixed'), fake_runner)
    assert [s.scenario for s in out] == ['trapped', 'healthy', 'mixed']
    trapped, healthy, mixed = out
    assert trapped.counts == {'healthy': 0, 'recovering': 0, 'overloaded': 0, 'trapped': 4}
    assert (trapped.trapped, trapped.p_trapped, trapped.wilson95[1]) == (4, 1.0, 1.0)
    assert healthy.counts['healthy'] == 4 and healthy.p_trapped == 0.0
    assert mixed.counts == {'healthy': 2, 'recovering': 0, 'overloaded': 0, 'trapped': 2}
    assert mixed.wilson95 == wilson_interval(2, 4)


def test_run_sweep_uses_seeds_zero_to_n_minus_one():
    seen = []

    def runner(name, seed):
        seen.append(seed)
        return fake_runner('healthy', seed)

    run_sweep(5, ('x',), runner)
    assert seen == [0, 1, 2, 3, 4]


def test_run_sweep_passes_config():
    out = run_sweep(1, ('trapped',), fake_runner, ClassifierConfig(ttft_degraded_s=30.0))
    assert out[0].counts['healthy'] == 1


def test_run_sweep_other_labels():
    out = run_sweep(2, ('nosurge',), fake_runner)
    assert out[0].counts['overloaded'] == 2


@pytest.mark.parametrize('seeds,scenarios', [(0, ('trapped',)), (-3, ('trapped',)), (2, ())])
def test_run_sweep_rejects_bad_arguments(seeds, scenarios):
    with pytest.raises(ValueError):
        run_sweep(seeds, scenarios, fake_runner)


def test_run_sweep_propagates_runner_errors():
    with pytest.raises(ValueError, match='unknown scenario'):
        run_sweep(1, ('nope',), fake_runner)


def test_summarise_and_json_and_table():
    s = summarise('p', [Label.TRAPPED, Label.HEALTHY, Label.TRAPPED, Label.RECOVERING])
    assert isinstance(s, PresetSummary)
    assert s.n == 4 and s.trapped == 2 and s.p_trapped == 0.5
    data = to_json(4, [s])
    assert data['seeds'] == 4
    entry = data['scenarios']['p']
    assert entry['counts'] == {'healthy': 1, 'recovering': 1, 'overloaded': 0, 'trapped': 2}
    assert entry['wilson95'] == [round(x, 4) for x in wilson_interval(2, 4)]
    table = format_table(4, [s])
    assert 'seeds 0..3' in table
    assert table.splitlines()[-1].startswith('p ')
    assert '0.500' in table


def test_default_scenarios():
    assert DEFAULT_SCENARIOS == ('healthy', 'recovering', 'overloaded', 'trapped')


def test_wilson_matches_closed_form():
    k, n, z = 7, 30, 1.959963984540054
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    assert wilson_interval(k, n) == pytest.approx((centre - half, centre + half))
