# Per-bin recorder that turns simulator observations into a RunSeries.
# Each observation is charged to the bin containing the time it is given;
# the model decides which time that is (docs/simulator.md, "Per-bin outputs").
from typing import List, Optional

from trapdoor.series import RunSeries


class BinRecorder:
    """Accumulates per-bin counts and samples for n_bins bins of bin_s seconds.

    Observations at times outside [0, n_bins * bin_s) are ignored.
    """

    def __init__(self, bin_s: float, n_bins: int, slowdown_limit: float = 4.0,
                 itl_slo_s: float = 0.05, itl_ok_fraction_min: float = 0.95) -> None:
        if not bin_s > 0:
            raise ValueError('bin_s must be positive')
        if n_bins < 1:
            raise ValueError('n_bins must be >= 1')
        self.bin_s = float(bin_s)
        self.n_bins = int(n_bins)
        self.slowdown_limit = float(slowdown_limit)
        self.itl_slo_s = float(itl_slo_s)
        self.itl_ok_fraction_min = float(itl_ok_fraction_min)
        self.arrivals = [0] * n_bins
        self.never_started = [0] * n_bins
        self.departures = [0] * n_bins
        self.good = [0] * n_bins
        self.cohort_departures = [0] * n_bins
        self.cohort_good = [0] * n_bins
        self.removed = [0] * n_bins
        self.prompt_tokens = [0] * n_bins
        self.cached_tokens = [0] * n_bins
        self.ttft = [[] for _ in range(n_bins)]  # type: List[List[float]]
        self.first_wait = [[] for _ in range(n_bins)]  # type: List[List[float]]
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

    def _count(self, counts: List[int], time: float) -> None:
        i = self.bin_index(time)
        if i is not None:
            counts[i] += 1

    def record_arrival(self, time: float) -> None:
        self._count(self.arrivals, time)

    def record_never_started(self, arrival_time: float) -> None:
        """A session whose first call never started service, charged to its arrival bin."""
        self._count(self.never_started, arrival_time)

    def record_removed(self, time: float) -> None:
        self._count(self.removed, time)

    def record_call_start(self, time: float, prompt_tokens: int, cached_tokens: int) -> None:
        if not 0 <= cached_tokens <= prompt_tokens:
            raise ValueError('need 0 <= cached_tokens <= prompt_tokens')
        i = self.bin_index(time)
        if i is not None:
            self.prompt_tokens[i] += prompt_tokens
            self.cached_tokens[i] += cached_tokens

    def record_first_call_wait(self, start_time: float, wait_s: float) -> None:
        """Session arrival -> first service start, charged to the start bin."""
        if wait_s < 0:
            raise ValueError('wait_s must be non-negative')
        i = self.bin_index(start_time)
        if i is not None:
            self.first_wait[i].append(float(wait_s))

    def record_ttft(self, first_token_time: float, ttft_s: float) -> None:
        """Call submission -> first token, charged to the first-token bin."""
        if ttft_s < 0:
            raise ValueError('ttft_s must be non-negative')
        i = self.bin_index(first_token_time)
        if i is not None:
            self.ttft[i].append(float(ttft_s))

    def is_good(self, slowdown: float, itl_ok_fraction: float) -> bool:
        return slowdown <= self.slowdown_limit and itl_ok_fraction >= self.itl_ok_fraction_min

    def record_departure(self, time: float, slowdown: float, itl_ok_fraction: float,
                         arrival_time: Optional[float] = None) -> None:
        """A completed session; it is goodput if it met both SLOs.

        Charged to its departure bin and, when arrival_time is given, to its
        arrival bin's cohort.
        """
        good = self.is_good(slowdown, itl_ok_fraction)
        i = self.bin_index(time)
        if i is not None:
            self.departures[i] += 1
            if good:
                self.good[i] += 1
        if arrival_time is not None:
            j = self.bin_index(arrival_time)
            if j is not None:
                self.cohort_departures[j] += 1
                if good:
                    self.cohort_good[j] += 1

    def record_working_set(self, i: int, tokens: float) -> None:
        self.working_set[i] = float(tokens)

    def build(self, offered_per_hour: List[float], cache_capacity_tokens: float,
              surge_start_s: Optional[float] = None, surge_end_s: Optional[float] = None,
              reference_rate_per_hour: Optional[float] = None,
              kill_surge_sessions_at_s: Optional[float] = None,
              scenario: str = '', seed: Optional[int] = None) -> RunSeries:
        scale = 3600.0 / self.bin_s

        def per_hour(counts: List[int]) -> tuple:
            return tuple(n * scale for n in counts)

        hit = tuple(
            (c / p) if p > 0 else None
            for c, p in zip(self.cached_tokens, self.prompt_tokens)
        )
        return RunSeries(
            bin_s=self.bin_s,
            t=tuple(i * self.bin_s for i in range(self.n_bins)),
            offered_per_hour=tuple(float(x) for x in offered_per_hour),
            arrivals_per_hour=per_hour(self.arrivals),
            never_started_per_hour=per_hour(self.never_started),
            departures_per_hour=per_hour(self.departures),
            goodput_per_hour=per_hour(self.good),
            removed_per_hour=per_hour(self.removed),
            hit_rate=hit,
            ttft_s=tuple(tuple(x) for x in self.ttft),
            first_call_wait_s=tuple(tuple(x) for x in self.first_wait),
            working_set_tokens=tuple(self.working_set),
            cache_capacity_tokens=float(cache_capacity_tokens),
            surge_start_s=None if surge_start_s is None else float(surge_start_s),
            surge_end_s=None if surge_end_s is None else float(surge_end_s),
            slowdown_limit=self.slowdown_limit,
            itl_slo_s=self.itl_slo_s,
            itl_ok_fraction_min=self.itl_ok_fraction_min,
            reference_rate_per_hour=(None if reference_rate_per_hour is None
                                     else float(reference_rate_per_hour)),
            kill_surge_sessions_at_s=(None if kill_surge_sessions_at_s is None
                                      else float(kill_surge_sessions_at_s)),
            scenario=scenario,
            seed=seed,
            departures_by_arrival_per_hour=per_hour(self.cohort_departures),
            goodput_by_arrival_per_hour=per_hour(self.cohort_good),
        )
