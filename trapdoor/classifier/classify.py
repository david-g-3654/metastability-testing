# Trap classifier: labels a RunSeries healthy / recovering / overloaded / trapped.
# Pure logic over the RunSeries seam; never imports the simulator. The decision
# procedure is documented in docs/classifier.md. All thresholds come from
# ClassifierConfig and are provisional.
from dataclasses import dataclass
from typing import List, Optional, Tuple

from trapdoor.classifier.config import ClassifierConfig
from trapdoor.classifier.features import hit_rate, offered, sustain, window_bins
from trapdoor.series import Label, RunSeries


@dataclass(frozen=True)
class Classification:
    label: Label
    reason: str
    baseline_sustain: Optional[float]
    baseline_hit_rate: Optional[float]
    tail_sustain: Optional[float]
    tail_hit_rate: Optional[float]
    time_to_recover_s: Optional[float]
    config: ClassifierConfig


def _fmt(value: Optional[float]) -> str:
    return 'undefined' if value is None else '%.3f' % value


def _at_least(value: Optional[float], bound: float) -> bool:
    # Undefined statistics never satisfy a threshold.
    return value is not None and value >= bound


def _below(value: Optional[float], bound: float) -> bool:
    return value is not None and value < bound


def _post_surge_window_starts(series: RunSeries, surge_end_s: float, window_s: float) -> List[float]:
    """Starts of the rolling post-surge windows; the last window always ends at END."""
    end = series.duration_s
    starts = [u for u in series.t if u >= surge_end_s and u + window_s <= end]
    tail_start = end - window_s
    if not starts or starts[-1] != tail_start:
        # window_s is not a multiple of bin_s: the tail itself is the last window.
        starts.append(tail_start)
    return starts


def classify(series: RunSeries, config: Optional[ClassifierConfig] = None) -> Classification:
    cfg = config if config is not None else ClassifierConfig()
    end = series.duration_s
    tail = (end - cfg.window_s, end)
    if not window_bins(series, tail[0], tail[1]):
        raise ValueError(
            'run too short: tail window [%.0f, %.0f) s contains no full %.0f s bin'
            % (tail[0], tail[1], series.bin_s)
        )
    s_tail = sustain(series, tail[0], tail[1])
    h_tail = hit_rate(series, tail[0], tail[1])

    def result(label: Label, reason: str, s0: Optional[float] = None, h0: Optional[float] = None,
               ttr: Optional[float] = None) -> Classification:
        return Classification(
            label=label, reason=reason,
            baseline_sustain=s0, baseline_hit_rate=h0,
            tail_sustain=s_tail, tail_hit_rate=h_tail,
            time_to_recover_s=ttr, config=cfg,
        )

    # Rule 2: no surge. Without a demonstrated-healthy baseline we never say trapped.
    if series.surge_start_s is None:
        if _at_least(s_tail, cfg.baseline_sustain_min) and _at_least(h_tail, cfg.baseline_hit_rate_min):
            return result(Label.HEALTHY, (
                'no surge; tail sustain %s >= %.3f and tail hit rate %s >= %.3f'
                % (_fmt(s_tail), cfg.baseline_sustain_min, _fmt(h_tail), cfg.baseline_hit_rate_min)))
        return result(Label.OVERLOADED, (
            'no surge and tail below healthy minimums (sustain %s vs %.3f, hit rate %s vs %.3f)'
            % (_fmt(s_tail), cfg.baseline_sustain_min, _fmt(h_tail), cfg.baseline_hit_rate_min)))

    surge_start = series.surge_start_s
    surge_end = series.surge_end_s
    assert surge_end is not None  # guaranteed by RunSeries validation
    base = (cfg.warmup_s, surge_start)
    if not window_bins(series, base[0], base[1]):
        raise ValueError(
            'run too short: baseline window [%.0f, %.0f) s between warm-up and surge contains no full bin'
            % (base[0], base[1])
        )
    if surge_end + cfg.window_s > end:
        raise ValueError(
            'run too short: no full %.0f s window fits between surge end %.0f s and run end %.0f s'
            % (cfg.window_s, surge_end, end)
        )

    s0 = sustain(series, base[0], base[1])
    h0 = hit_rate(series, base[0], base[1])
    if s0 is None or h0 is None:
        raise ValueError(
            'baseline window [%.0f, %.0f) s is undefined (sustain %s, hit rate %s): no arrivals or no '
            'prompt tokens served before the surge' % (base[0], base[1], _fmt(s0), _fmt(h0))
        )

    # Rule 3: the pre-surge baseline must itself be healthy.
    if s0 < cfg.baseline_sustain_min or h0 < cfg.baseline_hit_rate_min:
        return result(Label.OVERLOADED, (
            'pre-surge baseline not healthy (sustain %.3f vs %.3f, hit rate %.3f vs %.3f)'
            % (s0, cfg.baseline_sustain_min, h0, cfg.baseline_hit_rate_min)), s0, h0)

    # Rule 4: rolling post-surge windows.
    s_need = cfg.goodput_recovered_fraction * s0
    h_need = cfg.hit_rate_recovered_fraction * h0
    windows: List[Tuple[float, bool]] = []
    for u in _post_surge_window_starts(series, surge_end, cfg.window_s):
        ok = (_at_least(sustain(series, u, u + cfg.window_s), s_need)
              and _at_least(hit_rate(series, u, u + cfg.window_s), h_need))
        windows.append((u, ok))

    # Rule 5: tail recovered; find the start of the final all-ok run of windows.
    if windows[-1][1]:
        j = len(windows) - 1
        while j > 0 and windows[j - 1][1]:
            j -= 1
        ttr = windows[j][0] - surge_end
        if ttr <= cfg.healthy_grace_s:
            return result(Label.HEALTHY, (
                'recovered %.0f s after surge end (grace %.0f s); tail sustain %s, hit rate %s vs baseline %.3f, %.3f'
                % (ttr, cfg.healthy_grace_s, _fmt(s_tail), _fmt(h_tail), s0, h0)), s0, h0, ttr)
        return result(Label.RECOVERING, (
            'recovered %.0f s after surge end; tail sustain %s, hit rate %s vs baseline %.3f, %.3f'
            % (ttr, _fmt(s_tail), _fmt(h_tail), s0, h0)), s0, h0, ttr)

    # Rule 6: tail not recovered.
    off_tail = offered(series, tail[0], tail[1])
    off_base = offered(series, base[0], base[1])
    assert off_tail is not None and off_base is not None  # both windows have bins
    if off_tail > off_base * (1 + cfg.load_tolerance):
        return result(Label.OVERLOADED, (
            'tail not recovered but offered load %.1f/h exceeds baseline %.1f/h by more than %.0f%%'
            % (off_tail, off_base, cfg.load_tolerance * 100)), s0, h0)
    if (_below(s_tail, cfg.goodput_trapped_fraction * s0)
            and _below(h_tail, cfg.hit_rate_trapped_fraction * h0)):
        return result(Label.TRAPPED, (
            'trapped: offered load back to baseline (%.1f/h vs %.1f/h) yet tail sustain %s < %.3f and '
            'hit rate %s < %.3f' % (off_tail, off_base, _fmt(s_tail), cfg.goodput_trapped_fraction * s0,
                                   _fmt(h_tail), cfg.hit_rate_trapped_fraction * h0)), s0, h0)
    return result(Label.RECOVERING, (
        'tail not recovered (sustain %s vs %.3f, hit rate %s vs %.3f) but not deep enough to call trapped'
        % (_fmt(s_tail), s_need, _fmt(h_tail), h_need)), s0, h0)
