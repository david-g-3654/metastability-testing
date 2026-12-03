# End to end: real simulator presets and interventions through the real classifier,
# CLI and sweep. No fakes in this file.
import json

import pytest

from trapdoor.classifier import classify
from trapdoor.cli import main
from trapdoor.series import Label
from trapdoor.sim import INTERVENTIONS, SCENARIOS, intervention, scenario, simulate
from trapdoor.sweep import DEFAULT_SCENARIOS

_CACHE = {}


def _preset(name, seed):
    key = ('scenario', name, seed)
    if key not in _CACHE:
        _CACHE[key] = simulate(scenario(name, seed=seed))
    return _CACHE[key]


def _intervention(name, seed):
    key = ('intervention', name, seed)
    if key not in _CACHE:
        _CACHE[key] = simulate(intervention(name, seed=seed))
    return _CACHE[key]


def test_preset_lists_match():
    assert tuple(SCENARIOS) == DEFAULT_SCENARIOS
    assert tuple(INTERVENTIONS) == ('kill_surge_sessions', 'post_surge_low', 'post_surge_high')


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_trapped_preset_is_trapped(seed):
    series = _preset('trapped', seed)
    assert series.surge_start_s is not None
    assert series.scenario == 'trapped' and series.seed == seed
    c = classify(series)
    assert c.label is Label.TRAPPED, c.reason
    # Degraded, not dead: sessions still complete in the final two windows.
    assert c.windows[-2].departures_per_hour > 0 and c.windows[-1].departures_per_hour > 0


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_healthy_preset_is_healthy(seed):
    c = classify(_preset('healthy', seed))
    assert c.label is Label.HEALTHY, c.reason


def test_recovering_preset_is_recovering():
    c = classify(_preset('recovering', 0))
    assert c.label is Label.RECOVERING, c.reason


def test_overloaded_preset_is_overloaded():
    c = classify(_preset('overloaded', 0))
    assert c.label is Label.OVERLOADED, c.reason


def test_killing_surge_sessions_escapes_the_trap():
    trapped = classify(_preset('trapped', 0))
    assert trapped.label is Label.TRAPPED, trapped.reason
    killed_series = _intervention('kill_surge_sessions', 0)
    assert killed_series.kill_surge_sessions_at_s is not None
    killed = classify(killed_series)
    assert killed.label is not Label.TRAPPED, killed.reason
    assert not killed.windows[-1].degraded, killed.reason


def test_low_post_surge_rate_is_not_trapped():
    c = classify(_intervention('post_surge_low', 0))
    assert c.label in (Label.HEALTHY, Label.RECOVERING), c.reason


def test_high_post_surge_rate_stays_trapped():
    c = classify(_intervention('post_surge_high', 0))
    assert c.label is Label.TRAPPED, c.reason


def test_simulation_is_deterministic():
    again = simulate(scenario('trapped', seed=0))
    assert again == _preset('trapped', 0)
    assert classify(again) == classify(_preset('trapped', 0))


def test_cli_runs_real_simulator(capsys):
    assert main(['run', '--scenario', 'trapped', '--seed', '0', '--json']) == 0
    data = json.loads(capsys.readouterr().out)
    assert data['label'] == 'trapped'
    assert data['statistics']['tail_departures_over_reference'] is not None


def test_cli_unknown_scenario_with_real_simulator(capsys):
    assert main(['run', '--scenario', 'no-such-scenario']) == 2
    assert capsys.readouterr().err


def test_tiny_real_sweep(capsys):
    assert main(['sweep', '--seeds', '2', '--scenario', 'healthy', '--json']) == 0
    data = json.loads(capsys.readouterr().out)
    healthy = data['scenarios']['healthy']
    assert healthy['n'] == 2
    assert healthy['counts']['healthy'] == 2 and healthy['trapped'] == 0
    assert healthy['wilson95'][0] == 0.0
