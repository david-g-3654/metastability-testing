# Per-bin recorder that turns simulator observations into a RunSeries.
from typing import List, Optional

from trapdoor.series import RunSeries


class BinRecorder:
    """Accumulates per-bin counts for a run of n_bins bins of bin_s seconds.

    Observations at times outside [0, n_bins * bin_s) are ignored.
    """

    def __init__(self, bin_s: float, n_bins: int, slowdown_limit: float = 4.0) -> None:
        if not bin_s > 0:
            raise ValueError('bin_s must be positive')
        if n_bins < 1:
            raise ValueError('n_bins must be >= 1')
        self.bin_s = float(bin_s)
        self.n_bins = int(n_bins)
        self.slowdown_limit = float(slowdown_limit)
        self.arrivals = [0] * n_bins
        self.completions = [0] * n_bins
        self.good = [0] * n_bins
        self.prompt_tokens = [0] * n_bins
        self.cached_tokens = [0] * n_bins
        self.working_set = [0.0] * n_bins

    def bin_index(self, time: float) -> Optional[int]:
        if time < 0:
            return None
        i = int(time // self.bin_s)
        if i >= self.n_bins:
            return None
        return i

    def bin_end(self, i: int) -> float:
        return (i + 1) * self.bin_s

    def record_arrival(self, time: float) -> None:
        i = self.bin_index(time)
        if i is not None:
            self.arrivals[i] += 1

    def record_call_start(self, time: float, prompt_tokens: int, cached_tokens: int) -> None:
        if not 0 <= cached_tokens <= prompt_tokens:
            raise ValueError('need 0 <= cached_tokens <= prompt_tokens')
        i = self.bin_index(time)
        if i is not None:
            self.prompt_tokens[i] += prompt_tokens
            self.cached_tokens[i] += cached_tokens

    def record_completion(self, time: float, slowdown: float) -> None:
        i = self.bin_index(time)
        if i is not None:
            self.completions[i] += 1
            if slowdown <= self.slowdown_limit:
                self.good[i] += 1

    def record_working_set(self, i: int, tokens: float) -> None:
        self.working_set[i] = float(tokens)

    def build(self, offered_per_hour: List[float], cache_capacity_tokens: float,
              surge_start_s: Optional[float] = None, surge_end_s: Optional[float] = None,
              scenario: str = '', seed: Optional[int] = None) -> RunSeries:
        scale = 3600.0 / self.bin_s
        hit = tuple(
            (c / p) if p > 0 else None
            for c, p in zip(self.cached_tokens, self.prompt_tokens)
        )
        return RunSeries(
            bin_s=self.bin_s,
            t=tuple(i * self.bin_s for i in range(self.n_bins)),
            offered_per_hour=tuple(float(x) for x in offered_per_hour),
            arrivals_per_hour=tuple(n * scale for n in self.arrivals),
            goodput_per_hour=tuple(n * scale for n in self.good),
            hit_rate=hit,
            working_set_tokens=tuple(self.working_set),
            cache_capacity_tokens=float(cache_capacity_tokens),
            surge_start_s=None if surge_start_s is None else float(surge_start_s),
            surge_end_s=None if surge_end_s is None else float(surge_end_s),
            slowdown_limit=self.slowdown_limit,
            scenario=scenario,
            seed=seed,
        )
