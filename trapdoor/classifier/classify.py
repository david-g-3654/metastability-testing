# Trap classifier: labels a RunSeries healthy / recovering / overloaded / trapped
# following the trapped-state rule of Lu et al. (arXiv 2611.02543, section 7.1, per
# our reading from a summary). Pure logic over the RunSeries seam; never imports the
# simulator. The decision procedure and the provenance of every rule are in
# docs/classifier.md.
from dataclasses import dataclass
from typing import List, Optional, Tuple

from trapdoor.classifier.config import ClassifierConfig
from trapdoor.classifier.features import (
    EPS, WindowStats, at_least, degraded_criteria, hit_rate, metric_degraded, window_bins,
    window_stats,
)
from trapdoor.series import Label, RunSeries


@dataclass(frozen=True)
class Classification:
    label: Label
    reason: str
    windows: Tuple[WindowStats, ...]       # chronological; [-2] and [-1] are the final two
    pre_trigger_hit_rate: Optional[float]
    improvement: Optional[float]           # None unless both final windows are degraded
    config: ClassifierConfig


def _fmt(value: Optional[float]) -> str:
    return 'undefined' if value is None else '%.3f' % value


def _span(w: WindowStats) -> str:
    return '[%.0f, %.0f) s' % (w.start_s, w.end_s)


def _criteria(w: WindowStats, cfg: ClassifierConfig) -> str:
    return '; '.join(degraded_criteria(w, cfg))


def evaluation_windows(series: RunSeries, cfg: ClassifierConfig) -> Tuple[WindowStats, ...]:
    """Windows [END-(k+1)w, END-kw) tiled backwards while the start is >= 0 (step 1)."""
    end = series.duration_s
    w = cfg.window_s
    count = int((end + EPS) // w)
    if count < 2:
        raise ValueError(
            'run too short: %.0f s holds fewer than two %.0f s windows' % (end, w))
    spans = []
    for k in range(count):
        start = max(0.0, end - (k + 1) * w)
        spans.append((start, end - k * w))
    spans.reverse()
    for start, stop in spans[-2:]:
        if not window_bins(series, start, stop):
            raise ValueError(
                'run too short: final window [%.0f, %.0f) s contains no full %.0f s bin'
                % (start, stop, series.bin_s))
    return tuple(window_stats(series, start, stop, cfg) for start, stop in spans)


def pre_trigger_hit_rate(series: RunSeries, cfg: ClassifierConfig) -> Optional[float]:
    """H0: hit rate over [max(0, trigger - baseline_window_s), trigger); None if undefined (step 3)."""
    if series.surge_start_s is None:
        return None
    trigger = series.surge_start_s
    return hit_rate(series, max(0.0, trigger - cfg.baseline_window_s), trigger)


def improvement(w1: WindowStats, w2: WindowStats, cfg: ClassifierConfig) -> float:
    """Step 4: min relative improvement over the metrics degraded in W1 (0.0 if none)."""
    gains: List[float] = []
    for name in cfg.improvement_metrics:
        v1 = getattr(w1, name)
        if not metric_degraded(name, v1, cfg):
            continue
        v2 = getattr(w2, name)
        if v2 is None or not v1 > 0:
            gains.append(0.0)
        else:
            gains.append((v1 - v2) / v1)
    return min(gains) if gains else 0.0


def classify(series: RunSeries, config: Optional[ClassifierConfig] = None) -> Classification:
    cfg = config if config is not None else ClassifierConfig()
    windows = evaluation_windows(series, cfg)
    w1, w2 = windows[-2], windows[-1]
    h0 = pre_trigger_hit_rate(series, cfg)

    def result(label: Label, reason: str, imp: Optional[float] = None) -> Classification:
        return Classification(label=label, reason=reason, windows=windows,
                              pre_trigger_hit_rate=h0, improvement=imp, config=cfg)

    if not w1.degraded and not w2.degraded:
        return result(Label.HEALTHY, 'neither final window %s nor %s is degraded'
                      % (_span(w1), _span(w2)))
    if w1.degraded and not w2.degraded:
        return result(Label.RECOVERING, 'final window %s is no longer degraded; the one before it %s '
                      'was (%s)' % (_span(w2), _span(w1), _criteria(w1, cfg)))
    if not w1.degraded:
        return result(Label.OVERLOADED, 'final window %s became degraded (%s) after a non-degraded '
                      'window %s; our fallback label for a fresh degradation'
                      % (_span(w2), _criteria(w2, cfg), _span(w1)))

    imp = improvement(w1, w2, cfg)
    both = 'both final windows degraded (%s: %s; %s: %s)' % (
        _span(w1), _criteria(w1, cfg), _span(w2), _criteria(w2, cfg))
    if at_least(imp, cfg.improvement_min_fraction):
        return result(Label.RECOVERING, '%s but improving: improvement %.3f >= %g'
                      % (both, imp, cfg.improvement_min_fraction), imp)
    not_improving = '%s and not improving (improvement %.3f < %g)' % (
        both, imp, cfg.improvement_min_fraction)

    trigger = series.surge_start_s
    if trigger is None:
        return result(Label.OVERLOADED, '%s; our fallback: no trigger (surge) in the run, so it '
                      'cannot be called trapped' % not_improving, imp)
    elapsed = w1.end_s - trigger
    if not at_least(elapsed, cfg.min_time_after_trigger_s):
        return result(Label.OVERLOADED, '%s; our fallback: windows end too early, the second-to-last '
                      'window ends %.0f s after the trigger < %.0f s'
                      % (not_improving, elapsed, cfg.min_time_after_trigger_s), imp)
    if h0 is None or w1.hit_rate is None or w2.hit_rate is None:
        return result(Label.OVERLOADED, '%s; our fallback: hit rate undefined (pre-trigger %s, '
                      'windows %s, %s)' % (not_improving, _fmt(h0), _fmt(w1.hit_rate),
                                           _fmt(w2.hit_rate)), imp)
    drop1, drop2 = h0 - w1.hit_rate, h0 - w2.hit_rate
    if at_least(drop1, cfg.hit_rate_drop_min) and at_least(drop2, cfg.hit_rate_drop_min):
        return result(Label.TRAPPED, '%s, %.0f s after the trigger, with cache reuse lost: hit rate '
                      '%.3f -> %.3f, %.3f (drops %.3f, %.3f >= %g)'
                      % (not_improving, elapsed, h0, w1.hit_rate, w2.hit_rate, drop1, drop2,
                         cfg.hit_rate_drop_min), imp)
    return result(Label.OVERLOADED, '%s; cache reuse retained: hit rate %.3f -> %.3f, %.3f '
                  '(drops %.3f, %.3f; trapped needs both >= %g)'
                  % (not_improving, h0, w1.hit_rate, w2.hit_rate, drop1, drop2,
                     cfg.hit_rate_drop_min), imp)
