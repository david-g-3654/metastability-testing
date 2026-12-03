import json

import pytest

from trapdoor.cli import main
from trapdoor.series import RunSeries

_KNOWN = ('healthy', 'trapped')


def _fake_series(name, seed):
    # 7200 s, bin 60 s. 'trapped': surge [1800, 2400), then collapse at baseline load.
    n = 120
    t = tuple(i * 60.0 for i in range(n))
    surge = name == 'trapped'
    good, hits = [], []
    for ti in t:
        if surge and ti >= 2400.0:
            good.append(12.0)
            hits.append(0.27)
        else:
            good.append(100.0)
            hits.append(0.95)
    return RunSeries(
        bin_s=60.0, t=t, offered_per_hour=(100.0,) * n, arrivals_per_hour=(100.0,) * n,
        goodput_per_hour=tuple(good), hit_rate=tuple(hits),
        working_set_tokens=(500.0,) * n, cache_capacity_tokens=1000.0,
        surge_start_s=1800.0 if surge else None, surge_end_s=2400.0 if surge else None,
        scenario=name, seed=seed,
    )


def fake_runner(name, seed):
    if name not in _KNOWN:
        raise ValueError('unknown scenario %r; valid: %s' % (name, ', '.join(_KNOWN)))
    return _fake_series(name, seed)


def test_text_output_contains_label(capsys):
    assert main(['run', '--scenario', 'trapped', '--seed', '3'], runner=fake_runner) == 0
    out = capsys.readouterr().out
    assert 'label:    trapped' in out
    assert 'seed 3' in out
    assert 'tail_hit_rate' in out


def test_text_output_healthy_default_seed(capsys):
    seen = []

    def runner(name, seed):
        seen.append((name, seed))
        return fake_runner(name, seed)

    assert main(['run', '--scenario', 'healthy'], runner=runner) == 0
    assert seen == [('healthy', 0)]
    assert 'healthy' in capsys.readouterr().out


def test_json_output(capsys):
    assert main(['run', '--scenario', 'trapped', '--json'], runner=fake_runner) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {'scenario', 'seed', 'label', 'reason', 'statistics'}
    assert data['scenario'] == 'trapped' and data['seed'] == 0
    assert data['label'] == 'trapped'
    stats = data['statistics']
    for key in ('baseline_sustain', 'baseline_hit_rate', 'tail_sustain', 'tail_hit_rate',
                'time_to_recover_s'):
        assert key in stats
    assert stats['tail_hit_rate'] == pytest.approx(0.27)


def test_unknown_scenario_returns_2(capsys):
    assert main(['run', '--scenario', 'nope'], runner=fake_runner) == 2
    captured = capsys.readouterr()
    assert 'unknown scenario' in captured.err
    assert captured.out == ''


def test_classifier_value_error_returns_2(capsys):
    def short_runner(name, seed):
        return RunSeries(
            bin_s=60.0, t=(0.0,), offered_per_hour=(1.0,), arrivals_per_hour=(1.0,),
            goodput_per_hour=(1.0,), hit_rate=(1.0,), working_set_tokens=(0.0,),
            cache_capacity_tokens=1.0, surge_start_s=0.0, surge_end_s=30.0,
        )
    assert main(['run', '--scenario', 'x'], runner=short_runner) == 2
    assert 'too short' in capsys.readouterr().err


def test_missing_subcommand_returns_2(capsys):
    assert main([], runner=fake_runner) == 2
