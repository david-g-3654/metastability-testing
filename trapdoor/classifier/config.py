# Classifier thresholds. Every number the classifier compares against lives here.
# ALL values are provisional: the BASIN paper's exact trapped-state thresholds are
# unverified (TRAPDOOR.md, 'Unverified items to confirm').
from dataclasses import dataclass


@dataclass(frozen=True)
class ClassifierConfig:
    # Provisional. Seconds at run start excluded from the baseline window (cache warm-up).
    warmup_s: float = 600.0
    # Provisional. Length in seconds of the tail window and of each post-surge rolling window.
    window_s: float = 900.0
    # Provisional. Minimum goodput/arrivals ratio for a window to count as healthy.
    baseline_sustain_min: float = 0.8
    # Provisional. Minimum prefix hit rate for a window to count as healthy.
    baseline_hit_rate_min: float = 0.5
    # Provisional. A post-surge window is recovered when sustain >= this * baseline sustain ...
    goodput_recovered_fraction: float = 0.8
    # Provisional. ... and hit rate >= this * baseline hit rate.
    hit_rate_recovered_fraction: float = 0.8
    # Provisional. Trapped requires tail sustain < this * baseline sustain ...
    goodput_trapped_fraction: float = 0.5
    # Provisional. ... and tail hit rate < this * baseline hit rate.
    hit_rate_trapped_fraction: float = 0.6
    # Provisional. Tail offered load above baseline offered * (1 + this) means overload, not a trap.
    load_tolerance: float = 0.1
    # Provisional. Recoveries completing within this many seconds after the surge count as healthy.
    healthy_grace_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.warmup_s >= 0:
            raise ValueError('warmup_s must be non-negative, got %r' % (self.warmup_s,))
        if not self.window_s > 0:
            raise ValueError('window_s must be positive, got %r' % (self.window_s,))
        for name in (
            'baseline_sustain_min',
            'baseline_hit_rate_min',
            'goodput_recovered_fraction',
            'hit_rate_recovered_fraction',
            'goodput_trapped_fraction',
            'hit_rate_trapped_fraction',
        ):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError('%s must be in (0, 1], got %r' % (name, value))
        if self.goodput_trapped_fraction > self.goodput_recovered_fraction:
            raise ValueError('goodput_trapped_fraction must not exceed goodput_recovered_fraction')
        if self.hit_rate_trapped_fraction > self.hit_rate_recovered_fraction:
            raise ValueError('hit_rate_trapped_fraction must not exceed hit_rate_recovered_fraction')
        if not self.load_tolerance >= 0:
            raise ValueError('load_tolerance must be non-negative, got %r' % (self.load_tolerance,))
        if not self.healthy_grace_s >= 0:
            raise ValueError('healthy_grace_s must be non-negative, got %r' % (self.healthy_grace_s,))
