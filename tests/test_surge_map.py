import json

import pytest

from trapdoor.cli import main
from trapdoor.series import Label, RunSeries
from trapdoor.surge_map import (format_grid, live_sessions_at_end, run_surge_map, to_json)

N = 150  # 9000 s of 60 s bins: a warm-up, then the paper's two hours
SURGE = (2700.0, 3300.0)


def _series(trapped, live_growth=0.0):
    """A run that is trapped (degraded, low hit rate) or healthy after the surge."""
    t = tuple(i * 60.0 for i in range(N))
    bad = [trapped and ti >= SURGE[0] for ti in t]
    return RunSeries(
        bin_s=60.0, t=t, offered_per_hour=(100.0,) * N,
        arrivals_per_hour=(100.0 + live_growth,) * N,
        never_started_per_hour=(0.0,) * N, departures_per_hour=(100.0,) * N,
        goodput_per_hour=(100.0,) * N, removed_per_hour=(0.0,) * N,
        hit_rate=tuple(0.3 if b else 0.95 for b in bad),
        ttft_s=tuple((30.0,) if b else (1.0,) for b in bad),
        first_call_wait_s=((0.5,),) * N, working_set_tokens=(0.0,) * N,
        cache_capacity_tokens=1.0, surge_start_s=SURGE[0], surge_end_s=SURGE[1])


def fake_runner(calls=None):
    """Trapped when surge >= 1 and post >= 0.3; the control is trapped at post >= 0.9."""
    def runner(surge, post, seed, control):
        if calls is not None:
            calls.append((surge, post, seed, control))
        if control:
            return _series(post >= 0.9)
        return _series(surge >= 1.0 and post >= 0.3, live_growth=60.0 if surge >= 1.0 else 0.0)
    return runner


def test_live_sessions_at_end():
    assert live_sessions_at_end(_series(False)) == pytest.approx(0.0)
    assert live_sessions_at_end(_series(False, live_growth=60.0)) == pytest.approx(150.0)


def test_cells_count_only_traps_the_surge_caused():
    cells = run_surge_map(2, (0.5, 1.0), (0.1, 0.3, 0.9), fake_runner())
    assert [(c.surge_size, c.post_fraction) for c in cells] == [
        (0.5, 0.1), (0.5, 0.3), (0.5, 0.9), (1.0, 0.1), (1.0, 0.3), (1.0, 0.9)]
    by = dict(((c.surge_size, c.post_fraction), c) for c in cells)
    assert by[(1.0, 0.3)].surge_trapped == 2
    assert by[(1.0, 0.3)].run_counts[Label.TRAPPED.value] == 2
    # Trapped, but so is the control: not the surge's doing.
    assert by[(1.0, 0.9)].run_counts[Label.TRAPPED.value] == 2
    assert by[(1.0, 0.9)].surge_trapped == 0
    assert by[(1.0, 0.9)].control_counts[Label.TRAPPED.value] == 2
    assert by[(0.5, 0.3)].surge_trapped == 0
    assert by[(1.0, 0.1)].mean_live_end == pytest.approx(150.0)
    assert by[(1.0, 0.1)].control_mean_live_end == pytest.approx(0.0)


def test_controls_run_once_per_rate_and_seed():
    calls = []
    run_surge_map(2, (0.5, 1.0, 3.0), (0.1, 0.3), fake_runner(calls))
    controls = [c for c in calls if c[3]]
    assert sorted(controls) == sorted({(0.0, p, s, True) for p in (0.1, 0.3) for s in (0, 1)})
    assert len(calls) - len(controls) == 3 * 2 * 2


@pytest.mark.parametrize('args', [(0, (1.0,), (0.1,)), (1, (), (0.1,)), (1, (1.0,), ())])
def test_bad_arguments_rejected(args):
    with pytest.raises(ValueError):
        run_surge_map(*args, runner=fake_runner())


def test_grid_and_json():
    cells = run_surge_map(2, (0.5, 1.0), (0.1, 0.3, 0.9), fake_runner())
    text = format_grid(2, cells)
    assert '+100%' in text and '+50%' in text
    row = [line for line in text.splitlines() if line.startswith('+100%')][0]
    assert row.split()[1:] == ['0/2', '2/2', '0/2*']
    control = [line for line in text.splitlines() if line.startswith('control')][0]
    assert control.split()[1:4] == ['0', '0', '2']
    data = to_json(2, cells)
    assert data['seeds'] == 2 and len(data['cells']) == 6
    assert data['cells'][4]['surge_trapped'] == 2


def test_cli_text_and_json(capsys):
    argv = ['surge-map', '--seeds', '2', '--surge', '1', '--post', '0.3', '--post', '0.9']
    assert main(argv, map_runner=fake_runner()) == 0
    assert '2/2' in capsys.readouterr().out
    assert main(argv + ['--json'], map_runner=fake_runner()) == 0
    data = json.loads(capsys.readouterr().out)
    assert [c['surge_trapped'] for c in data['cells']] == [2, 0]
    assert main(['surge-map', '--post', '0'], map_runner=fake_runner()) == 2


def test_cli_on_the_simulator(capsys):
    # The paper's section 5.2 shape at one seed: a +300 % surge traps the
    # deployment at a post-surge rate it would sustain without the surge; a
    # +100 % surge does not.
    argv = ['surge-map', '--seeds', '1', '--surge', '1', '--surge', '3', '--post', '0.5', '--json']
    assert main(argv) == 0
    cells = dict(((c['surge_size'], c['post_fraction']), c)
                 for c in json.loads(capsys.readouterr().out)['cells'])
    assert cells[(3.0, 0.5)]['surge_trapped'] == 1
    assert cells[(1.0, 0.5)]['run_counts']['healthy'] == 1


def test_surge_by_load_follows_the_paper_schedule():
    from trapdoor.sim import scenario, surge_by_load
    ref = scenario('trapped', 0).reference_rate_per_s
    cfg = surge_by_load(4, 3.0, 0.2)
    assert cfg.seed == 4
    warm = cfg.surge_start_s - 900.0  # surge in minutes 15-25 after the warm-up
    assert (cfg.surge_end_s - warm, cfg.duration_s - warm) == (1500.0, 7200.0)
    assert cfg.rate_at(0.0) == pytest.approx(0.5 * ref)
    assert cfg.rate_at(cfg.surge_start_s) == pytest.approx(4 * 0.5 * ref)  # +300 %
    assert cfg.rate_at(cfg.surge_end_s) == pytest.approx(0.2 * ref)
    ctl = surge_by_load(4, 3.0, 0.2, control=True)
    assert ctl.rate_at(ctl.surge_start_s) == pytest.approx(0.5 * ref)
    assert ctl.rate_at(ctl.surge_end_s) == pytest.approx(0.2 * ref)
    assert (ctl.surge_start_s, ctl.duration_s) == (cfg.surge_start_s, cfg.duration_s)
    with pytest.raises(ValueError):
        surge_by_load(0, -0.1, 0.5)
    with pytest.raises(ValueError):
        surge_by_load(0, 1.0, 0.0)


def test_plot_script_draws_every_cell(tmp_path):
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(__file__), os.pardir, 'scripts', 'plot_surge_map.py')
    spec = importlib.util.spec_from_file_location('plot_surge_map', path)
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    cells = run_surge_map(3, (0.5, 1.0), (0.1, 0.3, 0.9), fake_runner())
    src = tmp_path / 'map.json'
    src.write_text(json.dumps(to_json(3, cells)))
    assert plot.main([str(src), str(tmp_path / 'out' / 'map')]) == 0
    for theme in ('light', 'dark'):
        svg = (tmp_path / 'out' / ('map_%s.svg' % theme)).read_text()
        assert svg.count('<title>') == 1 + 6  # the chart, then one per cell
        assert '3/3' in svg and 'control' in svg
    assert [plot._shade_index(k, 3) for k in (1, 2, 3)] == [0, 1, 2]
