# End to end: real simulator presets through the real classifier and CLI.
import pytest

from trapdoor.classifier import classify
from trapdoor.cli import main
from trapdoor.series import Label
from trapdoor.sim import SCENARIOS, scenario, simulate

_CACHE = {}


def _series(name, seed):
    key = (name, seed)
    if key not in _CACHE:
        _CACHE[key] = simulate(scenario(name, seed=seed))
    return _CACHE[key]


def test_scenarios_listed():
    assert set(SCENARIOS) == {'healthy', 'recovering', 'overloaded', 'trapped'}


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_trapped_preset_is_trapped(seed):
    series = _series('trapped', seed)
    assert series.surge_start_s is not None and series.surge_end_s is not None
    assert series.scenario == 'trapped' and series.seed == seed
    c = classify(series)
    assert c.label is Label.TRAPPED, c.reason


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_healthy_preset_is_healthy(seed):
    series = _series('healthy', seed)
    assert series.surge_start_s is None
    c = classify(series)
    assert c.label is Label.HEALTHY, c.reason


def test_recovering_preset_is_recovering():
    c = classify(_series('recovering', 0))
    assert c.label is Label.RECOVERING, c.reason


def test_overloaded_preset_is_overloaded():
    c = classify(_series('overloaded', 0))
    assert c.label is Label.OVERLOADED, c.reason


def test_simulation_is_deterministic():
    a = simulate(scenario('trapped', seed=0))
    assert a == _series('trapped', 0)


def test_cli_runs_real_simulator(capsys):
    assert main(['run', '--scenario', 'trapped', '--seed', '0']) == 0
    assert 'trapped' in capsys.readouterr().out


def test_cli_unknown_scenario_with_real_simulator(capsys):
    assert main(['run', '--scenario', 'no-such-scenario']) == 2
    assert capsys.readouterr().err
