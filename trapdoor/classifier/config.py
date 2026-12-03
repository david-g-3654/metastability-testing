# Classifier thresholds. Every number the classifier compares against lives here.
# 'paper*' = per our reading of section 7.1 of arXiv 2611.02543 (Lu et al.) from a
# summary, still to be re-checked verbatim. 'ours' = a choice this project made.
# See docs/classifier.md for the full provenance table.
from dataclasses import dataclass
from typing import Tuple

# Window statistics the improvement rule may compare (names of WindowStats fields).
IMPROVEMENT_METRIC_NAMES = ('median_ttft_s', 'median_first_call_wait_s', 'never_started_fraction')


@dataclass(frozen=True)
class ClassifierConfig:
    # paper*. Length in seconds of each evaluation window, tiled backwards from run end.
    window_s: float = 1200.0
    # paper*. A window is degraded when its median TTFT is strictly above this.
    ttft_degraded_s: float = 5.0
    # paper*. ... or its median first-call wait is strictly above this.
    first_call_wait_degraded_s: float = 300.0
    # paper*. ... or its never-started fraction is at least this.
    never_started_degraded_fraction: float = 0.25
    # paper* threshold, our operationalisation: a degraded run whose final window
    # improved by at least this fraction on every active metric is recovering.
    improvement_min_fraction: float = 0.25
    # ours. Metrics the improvement rule considers (WindowStats field names).
    improvement_metrics: Tuple[str, ...] = IMPROVEMENT_METRIC_NAMES
    # paper* (absolute drop). Trapped needs the hit rate of both final windows to sit
    # at least this far below the pre-trigger hit rate.
    hit_rate_drop_min: float = 0.10
    # paper*. Trapped needs the second-to-last window to end at least this long after the trigger.
    min_time_after_trigger_s: float = 2100.0
    # ours. Length of the pre-trigger window used for the baseline hit rate.
    baseline_window_s: float = 1200.0

    def __post_init__(self) -> None:
        for name in ('window_s', 'baseline_window_s'):
            value = getattr(self, name)
            if not value > 0:
                raise ValueError('%s must be positive, got %r' % (name, value))
        for name in ('ttft_degraded_s', 'first_call_wait_degraded_s', 'min_time_after_trigger_s'):
            value = getattr(self, name)
            if not value >= 0:
                raise ValueError('%s must be non-negative, got %r' % (name, value))
        for name in ('never_started_degraded_fraction', 'improvement_min_fraction', 'hit_rate_drop_min'):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError('%s must be in (0, 1], got %r' % (name, value))
        metrics = self.improvement_metrics
        if not isinstance(metrics, tuple) or not metrics:
            raise ValueError('improvement_metrics must be a non-empty tuple, got %r' % (metrics,))
        for name in metrics:
            if name not in IMPROVEMENT_METRIC_NAMES:
                raise ValueError('unknown improvement metric %r; valid: %s'
                                 % (name, ', '.join(IMPROVEMENT_METRIC_NAMES)))
        if len(set(metrics)) != len(metrics):
            raise ValueError('improvement_metrics must not repeat a metric, got %r' % (metrics,))
