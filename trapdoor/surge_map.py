# Surge-by-load map (paper section 5.2): for each surge size and post-surge
# arrival rate, run seeds 0..N-1 and a no-surge control with the same schedule,
# classify both, and count the traps the surge caused. Pure over an injectable
# runner; the simulator is imported lazily by default_map_runner.
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

from trapdoor.classifier import ClassifierConfig, classify
from trapdoor.series import Label, RunSeries

# (surge_size, post_fraction, seed, control) -> RunSeries
MapRunner = Callable[[float, float, int, bool], RunSeries]

# Surge sizes span the paper's section 4.1 range (+25 % to +300 %); section 5.2
# uses +100 % and +300 %. Post-surge rates are section 5.2's 0.1-0.9 lambda_ref.
DEFAULT_SURGES = (0.25, 0.5, 1.0, 2.0, 3.0)
DEFAULT_POST_FRACTIONS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
DEFAULT_SEEDS = 3


def default_map_runner(surge_size: float, post_fraction: float, seed: int,
                       control: bool) -> RunSeries:
    """Simulate one cell. Imports the simulator only when called."""
    from trapdoor.sim import simulate, surge_by_load
    return simulate(surge_by_load(seed, surge_size, post_fraction, control))


def live_sessions_at_end(series: RunSeries) -> float:
    """Sessions in the system at run end: arrivals - departures - removed."""
    scale = series.bin_s / 3600.0
    return sum((a - d - r) * scale for a, d, r in zip(
        series.arrivals_per_hour, series.departures_per_hour, series.removed_per_hour))


def _counts(labels: Sequence[Label]) -> Dict[str, int]:
    out = dict((label.value, 0) for label in Label)
    for label in labels:
        out[label.value] += 1
    return out


@dataclass(frozen=True)
class MapCell:
    surge_size: float
    post_fraction: float
    n: int
    run_counts: Dict[str, int]       # label value -> seeds, every Label present
    control_counts: Dict[str, int]
    # Seeds whose run is trapped while the control with the same seed is healthy:
    # traps the surge caused, the paper's comparison against no-surge controls.
    surge_trapped: int
    mean_live_end: float             # mean over seeds, run
    control_mean_live_end: float     # mean over seeds, control


def run_surge_map(seeds: int, surges: Sequence[float], post_fractions: Sequence[float],
                  runner: MapRunner,
                  config: Optional[ClassifierConfig] = None) -> Tuple[MapCell, ...]:
    """Classify every (surge, post-surge rate, seed) run and its control.

    Cells come out surge-major, in the given orders. A control depends only on
    the post-surge rate and the seed, so each is run once and shared.
    """
    if seeds < 1:
        raise ValueError('seeds must be at least 1, got %r' % (seeds,))
    if not surges or not post_fractions:
        raise ValueError('need at least one surge size and one post-surge rate')
    controls = {}
    for post in post_fractions:
        for seed in range(seeds):
            series = runner(0.0, post, seed, True)
            controls[(post, seed)] = (classify(series, config).label,
                                      live_sessions_at_end(series))
    cells = []
    for surge in surges:
        for post in post_fractions:
            labels, live, caused = [], [], 0
            for seed in range(seeds):
                series = runner(surge, post, seed, False)
                label = classify(series, config).label
                labels.append(label)
                live.append(live_sessions_at_end(series))
                if label is Label.TRAPPED and controls[(post, seed)][0] is Label.HEALTHY:
                    caused += 1
            ctl = [controls[(post, seed)] for seed in range(seeds)]
            cells.append(MapCell(
                surge_size=surge, post_fraction=post, n=seeds,
                run_counts=_counts(labels), control_counts=_counts([c[0] for c in ctl]),
                surge_trapped=caused,
                mean_live_end=sum(live) / seeds,
                control_mean_live_end=sum(c[1] for c in ctl) / seeds))
    return tuple(cells)


def to_json(seeds: int, cells: Sequence[MapCell]) -> dict:
    return {
        'seeds': seeds,
        'cells': [{
            'surge_size': c.surge_size,
            'post_fraction': c.post_fraction,
            'n': c.n,
            'run_counts': dict(c.run_counts),
            'control_counts': dict(c.control_counts),
            'surge_trapped': c.surge_trapped,
            'mean_live_end': round(c.mean_live_end, 1),
            'control_mean_live_end': round(c.control_mean_live_end, 1),
        } for c in cells],
    }


def format_grid(seeds: int, cells: Sequence[MapCell]) -> str:
    """Rows: surge size; columns: post-surge rate. Each cell: seeds trapped by the surge."""
    surges = sorted(set(c.surge_size for c in cells))
    posts = sorted(set(c.post_fraction for c in cells))
    by_key = dict(((c.surge_size, c.post_fraction), c) for c in cells)
    width = 7
    lines = [
        'Seeds (of %d) trapped by the surge: run trapped, no-surge control healthy.' % seeds,
        '"*" marks a rate where some control is not healthy, so a trap there is not',
        'the surge alone.',
        '',
        '%-10s' % 'surge' + ''.join(('%.2g' % p).rjust(width) for p in posts)
        + '   <- post-surge rate / lambda_ref',
    ]
    for surge in surges:
        row = '%-10s' % ('+%d%%' % round(surge * 100))
        for post in posts:
            c = by_key.get((surge, post))
            if c is None:
                row += '-'.rjust(width)
                continue
            mark = '*' if c.control_counts[Label.HEALTHY.value] < c.n else ''
            row += ('%d/%d%s' % (c.surge_trapped, c.n, mark)).rjust(width)
        lines.append(row)
    lines.append('')
    lines.append('%-10s' % 'control' + ''.join(
        _control_text(by_key, surges, post).rjust(width) for post in posts)
        + '   <- controls not healthy')
    return '\n'.join(lines)


def _control_text(by_key: dict, surges: Sequence[float], post: float) -> str:
    for surge in surges:
        c = by_key.get((surge, post))
        if c is not None:
            return '%d' % (c.n - c.control_counts[Label.HEALTHY.value])
    return '-'
