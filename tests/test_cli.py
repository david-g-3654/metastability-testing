import dataclasses
import json

import pytest

from trapdoor.cli import main
from trapdoor.series import RunSeries

_KNOWN = ('healthy', 'trapped')
REF = 200.0  # sessions/hour


def _fake_series(name, seed, reference=REF):
    # 7200 s, bin 60 s. 'trapped': surge [1800, 2400), then degraded with low hit rate.
    n = 120
    t = tuple(i * 60.0 for i in range(n))
    trapped = name == 'trapped'
    slow = [trapped and ti >= 1800.0 for ti in t]
    return RunSeries(
        bin_s=60.0, t=t, offered_per_hour=(100.0,) * n, arrivals_per_hour=(100.0,) * n,
        never_started_per_hour=(0.0,) * n,
        departures_per_hour=tuple(50.0 if s else 100.0 for s in slow),
        goodput_per_hour=tuple(10.0 if s else 100.0 for s in slow),
        removed_per_hour=(0.0,) * n,
        hit_rate=tuple(0.27 if s else 0.95 for s in slow),
        ttft_s=tuple((30.0,) if s else (0.5,) for s in slow),
        first_call_wait_s=tuple((900.0,) if s else (0.2,) for s in slow),
        working_set_tokens=(500.0,) * n, cache_capacity_tokens=1000.0,
        surge_start_s=1800.0 if trapped else None, surge_end_s=2400.0 if trapped else None,
        reference_rate_per_hour=reference, scenario=name, seed=seed,
    )


def fake_runner(name, seed):
    if name not in _KNOWN:
        raise ValueError('unknown scenario %r; valid: %s' % (name, ', '.join(_KNOWN)))
    return _fake_series(name, seed)


def test_text_output_contains_label_and_statistics(capsys):
    assert main(['run', '--scenario', 'trapped', '--seed', '3'], runner=fake_runner) == 0
    out = capsys.readouterr().out
    assert 'label:    trapped' in out
    assert 'seed 3' in out
    assert 'pre_trigger_hit_rate' in out and '0.95' in out
    assert 'improvement' in out
    assert '(0.250 of reference rate)' in out
    assert 'W1 [4800, 6000) s degraded' in out
    assert 'W2 [6000, 7200) s degraded' in out
    assert 'median_ttft_s' in out


def test_text_output_healthy_default_seed(capsys):
    seen = []

    def runner(name, seed):
        seen.append((name, seed))
        return fake_runner(name, seed)

    assert main(['run', '--scenario', 'healthy'], runner=runner) == 0
    assert seen == [('healthy', 0)]
    out = capsys.readouterr().out
    assert 'label:    healthy' in out
    assert 'not degraded' in out


def test_text_output_without_reference_rate(capsys):
    def runner(name, seed):
        return _fake_series(name, seed, reference=None)

    assert main(['run', '--scenario', 'trapped'], runner=runner) == 0
    out = capsys.readouterr().out
    assert 'of reference rate' not in out
    assert 'reference_rate_per_hour' in out


def test_json_output(capsys):
    assert main(['run', '--scenario', 'trapped', '--json'], runner=fake_runner) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {'scenario', 'seed', 'label', 'reason', 'statistics'}
    assert data['scenario'] == 'trapped' and data['seed'] == 0
    assert data['label'] == 'trapped'
    stats = data['statistics']
    assert stats['pre_trigger_hit_rate'] == pytest.approx(0.95)
    assert stats['improvement'] == pytest.approx(0.0)
    assert stats['tail_departures_per_hour'] == pytest.approx(50.0)
    assert stats['tail_departures_over_reference'] == pytest.approx(0.25)
    assert stats['reference_rate_per_hour'] == pytest.approx(REF)
    w1, w2 = stats['final_windows']
    assert (w2['start_s'], w2['end_s']) == (6000.0, 7200.0)
    assert w2['degraded'] is True
    assert w2['median_ttft_s'] == pytest.approx(30.0)
    assert w2['hit_rate'] == pytest.approx(0.27)
    assert w1['median_first_call_wait_s'] == pytest.approx(900.0)


def test_json_healthy_has_null_improvement(capsys):
    assert main(['run', '--scenario', 'healthy', '--json'], runner=fake_runner) == 0
    stats = json.loads(capsys.readouterr().out)['statistics']
    assert stats['improvement'] is None
    assert stats['pre_trigger_hit_rate'] is None


def test_unknown_scenario_returns_2(capsys):
    assert main(['run', '--scenario', 'nope'], runner=fake_runner) == 2
    captured = capsys.readouterr()
    assert 'unknown scenario' in captured.err
    assert captured.out == ''


def test_classifier_value_error_returns_2(capsys):
    def short_runner(name, seed):
        return RunSeries(
            bin_s=60.0, t=(0.0,), offered_per_hour=(1.0,), arrivals_per_hour=(1.0,),
            never_started_per_hour=(0.0,), departures_per_hour=(1.0,),
            goodput_per_hour=(1.0,), removed_per_hour=(0.0,), hit_rate=(1.0,),
            ttft_s=((0.1,),), first_call_wait_s=((0.1,),), working_set_tokens=(0.0,),
            cache_capacity_tokens=1.0,
        )
    assert main(['run', '--scenario', 'x'], runner=short_runner) == 2
    assert 'too short' in capsys.readouterr().err


def test_missing_subcommand_returns_2(capsys):
    assert main([], runner=fake_runner) == 2


def test_sweep_text_and_seed_range(capsys):
    seen = []

    def runner(name, seed):
        seen.append((name, seed))
        return fake_runner(name, seed)

    assert main(['sweep', '--seeds', '3', '--scenario', 'trapped', '--scenario', 'healthy'],
                runner=runner) == 0
    assert seen == [('trapped', 0), ('trapped', 1), ('trapped', 2),
                    ('healthy', 0), ('healthy', 1), ('healthy', 2)]
    out = capsys.readouterr().out
    assert 'seeds 0..2' in out
    assert '95% Wilson' in out
    lines = out.splitlines()
    assert lines[2].startswith('trapped') and '1.000' in lines[2]
    assert lines[3].startswith('healthy') and '0.000' in lines[3]


def test_sweep_json(capsys):
    assert main(['sweep', '--seeds', '2', '--scenario', 'trapped', '--json'], runner=fake_runner) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['seeds'] == 2
    trapped = data['scenarios']['trapped']
    assert trapped['n'] == 2 and trapped['trapped'] == 2
    assert trapped['counts'] == {'healthy': 0, 'recovering': 0, 'overloaded': 0, 'trapped': 2}
    assert trapped['p_trapped'] == 1.0
    assert trapped['wilson95'][1] == 1.0


def test_sweep_defaults_to_50_seeds_and_all_presets(capsys):
    seen = []

    def runner(name, seed):
        seen.append((name, seed))
        return _fake_series('trapped' if name == 'trapped' else 'healthy', seed)

    assert main(['sweep', '--json'], runner=runner) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['seeds'] == 50
    assert list(data['scenarios']) == sorted(['healthy', 'recovering', 'overloaded', 'trapped'])
    assert len(seen) == 200
    assert sorted(set(seed for _, seed in seen)) == list(range(50))


def test_sweep_unknown_scenario_returns_2(capsys):
    assert main(['sweep', '--seeds', '1', '--scenario', 'nope'], runner=fake_runner) == 2
    assert 'unknown scenario' in capsys.readouterr().err


@pytest.mark.parametrize('value', ['0', '-1', 'x'])
def test_sweep_rejects_bad_seed_count(value, capsys):
    assert main(['sweep', '--seeds', value], runner=fake_runner) == 2
    assert '--seeds' in capsys.readouterr().err


def test_no_fail_on_flag(capsys):
    assert main(['sweep', '--fail-on', 'trapped'], runner=fake_runner) == 2


# -- cohort ------------------------------------------------------------------------

def _cohort_series(good, completed, surge=True, n=120):
    # 7200 s, bin 60 s, surge [1800, 2400); 60 arrivals/h, so 60 in the cohort hour.
    base = _fake_series('trapped' if surge else 'healthy', 0)
    return dataclasses.replace(
        base, arrivals_per_hour=(60.0,) * n,
        departures_by_arrival_per_hour=(completed,) * n,
        goodput_by_arrival_per_hour=(good,) * n)


def _fake_cohort_runner(run, control):
    calls = []

    def runner(name, seed, duration_s):
        calls.append((name, seed, duration_s))
        return run, control
    runner.calls = calls
    return runner


def test_cohort_text_reports_run_control_and_ratio(capsys):
    runner = _fake_cohort_runner(_cohort_series(6.0, 30.0), _cohort_series(60.0, 60.0, False))
    assert main(['cohort', '--seed', '2', '--duration', '7200'], cohort_runner=runner) == 0
    assert runner.calls == [('trapped', 2, 7200.0)]
    out = capsys.readouterr().out
    assert 'arrivals in [2400, 6000) s' in out
    assert 'goodput over control: 0.100' in out
    assert 'warning' not in out


def test_cohort_json_and_short_run_warning(capsys):
    runner = _fake_cohort_runner(_cohort_series(0.0, 0.0), _cohort_series(30.0, 30.0, False))
    assert main(['cohort', '--json'], cohort_runner=runner) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['run'] == {'arrivals': 60.0, 'completed': 0.0, 'good': 0.0}
    assert data['control'] == {'arrivals': 60.0, 'completed': 30.0, 'good': 30.0}
    assert data['goodput_over_control'] == 0.0
    assert data['control_completed_fraction'] == 0.5 and data['run_too_short'] is True
    assert main(['cohort'], cohort_runner=runner) == 0
    assert 'warning: only 30 of 60 control sessions completed' in capsys.readouterr().out


def test_cohort_rejects_no_surge_or_short_run(capsys):
    control = _cohort_series(60.0, 60.0, False)
    assert main(['cohort'], cohort_runner=_fake_cohort_runner(control, control)) == 2
    assert 'has no surge' in capsys.readouterr().err
    full = _cohort_series(0.0, 0.0)
    short = dataclasses.replace(
        full, t=full.t[:90], **dict((f, getattr(full, f)[:90]) for f in (
            'offered_per_hour', 'arrivals_per_hour', 'never_started_per_hour',
            'departures_per_hour', 'goodput_per_hour', 'removed_per_hour', 'hit_rate', 'ttft_s',
            'first_call_wait_s', 'working_set_tokens', 'departures_by_arrival_per_hour',
            'goodput_by_arrival_per_hour')))
    assert main(['cohort'], cohort_runner=_fake_cohort_runner(short, control)) == 2
    assert 'raise --duration' in capsys.readouterr().err


def test_cohort_default_runner_on_the_simulator(capsys):
    assert main(['cohort', '--json']) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['run']['good'] == 0.0  # the known gap, docs/simulator.md
    assert data['control']['good'] == data['control']['arrivals'] > 0
