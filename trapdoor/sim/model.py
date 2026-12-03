# The agent-session serving model: Poisson session arrivals, closed-loop
# sessions with growing context, num_slots servers behind one FIFO call queue,
# and a shared LRU prefix cache. See docs/simulator.md.
import random
from collections import deque
from typing import Deque, Dict, List

from trapdoor.series import RunSeries
from trapdoor.sim.cache import PrefixCache
from trapdoor.sim.config import SimConfig
from trapdoor.sim.engine import EventLoop
from trapdoor.sim.metrics import BinRecorder


class _Session:
    __slots__ = ('sid', 'arrival', 'turns', 'calls_done', 'ideal_s', 'context')

    def __init__(self, sid: int, arrival: float, turns: int, context: int) -> None:
        self.sid = sid
        self.arrival = arrival
        self.turns = turns
        self.calls_done = 0
        self.ideal_s = 0.0
        self.context = context  # prompt tokens of the next (or in-flight) call


def offered_per_hour(config: SimConfig) -> List[float]:
    """Configured arrival rate averaged over each bin, in sessions/hour."""
    b = float(config.bin_s)
    return [config.mean_rate(i * b, (i + 1) * b) * 3600.0 for i in range(config.n_bins)]


class _Model:
    def __init__(self, config: SimConfig) -> None:
        self.cfg = config
        self.rng = random.Random(config.seed)
        self.loop = EventLoop()
        self.cache = PrefixCache(config.cache_capacity_tokens)
        self.rec = BinRecorder(config.bin_s, config.n_bins, config.slowdown_limit)
        self.end = float(config.duration_s)
        self.segments = config.rate_segments()
        self.sessions = {}  # type: Dict[int, _Session]
        self.queue = deque()  # type: Deque[int]
        self.free_slots = config.num_slots
        self.next_sid = 0
        self.working_set = 0

    # -- service-time model -------------------------------------------------
    def service_time(self, prompt_tokens: int, cached_tokens: int) -> float:
        cfg = self.cfg
        return (prompt_tokens - cached_tokens) / cfg.prefill_tokens_per_s + cfg.decode_s

    def warm_cached(self, calls_done: int) -> int:
        """Prefix a call would find with a never-evicting cache: the previous prompt."""
        if calls_done == 0:
            return 0
        prev = self.cfg.initial_context_tokens + (calls_done - 1) * self.cfg.context_growth_tokens
        return prev if prev <= self.cfg.cache_capacity_tokens else 0

    # -- arrivals ------------------------------------------------------------
    def next_arrival_time(self, now: float) -> float:
        """Next Poisson arrival after `now` under the piecewise-constant rate.

        Memorylessness lets us redraw from each rate boundary that is crossed.
        Returns a time >= end when there are no more arrivals.
        """
        t = now
        for start, stop, rate in self.segments:
            if stop <= t:
                continue
            t = max(t, start)
            candidate = t + self.rng.expovariate(rate)
            if candidate < stop:
                return candidate
            t = stop
        return self.end

    def schedule_next_arrival(self) -> None:
        t = self.next_arrival_time(self.loop.now)
        if t < self.end:
            self.loop.schedule(t, self.on_arrival)

    def on_arrival(self) -> None:
        cfg = self.cfg
        now = self.loop.now
        sid = self.next_sid
        self.next_sid += 1
        turns = self.rng.randint(cfg.turns_min, cfg.turns_max)
        session = _Session(sid, now, turns, cfg.initial_context_tokens)
        self.sessions[sid] = session
        self.working_set += session.context
        self.rec.record_arrival(now)
        self.submit_call(sid)
        self.schedule_next_arrival()

    # -- server ----------------------------------------------------------------
    def submit_call(self, sid: int) -> None:
        if self.free_slots > 0:
            self.free_slots -= 1
            self.start_call(sid)
        else:
            self.queue.append(sid)

    def start_call(self, sid: int) -> None:
        session = self.sessions[sid]
        now = self.loop.now
        prompt = session.context
        cached = min(self.cache.lookup(sid), prompt)
        self.rec.record_call_start(now, prompt, cached)
        duration = self.service_time(prompt, cached)
        session.ideal_s += self.service_time(prompt, self.warm_cached(session.calls_done))
        self.loop.schedule(now + duration, lambda: self.on_call_done(sid))

    def on_call_done(self, sid: int) -> None:
        cfg = self.cfg
        now = self.loop.now
        session = self.sessions[sid]
        session.calls_done += 1
        if session.calls_done >= session.turns:
            self.working_set -= session.context
            self.cache.release(sid)
            del self.sessions[sid]
            self.rec.record_completion(now, (now - session.arrival) / session.ideal_s)
        else:
            self.cache.store(sid, session.context)
            session.context += cfg.context_growth_tokens
            self.working_set += cfg.context_growth_tokens
            gap = self.rng.expovariate(1.0 / cfg.gap_mean_s)
            session.ideal_s += gap
            self.loop.schedule(now + gap, lambda: self.submit_call(sid))
        if self.queue:
            self.start_call(self.queue.popleft())
        else:
            self.free_slots += 1

    # -- run -----------------------------------------------------------------
    def sample_working_set(self, i: int) -> None:
        self.rec.record_working_set(i, self.working_set)

    def run(self) -> RunSeries:
        cfg = self.cfg
        n = cfg.n_bins
        # Samplers go in first so, at a bin edge, they run before any other
        # event at that instant: the sample is the state at the end of bin i.
        for i in range(n - 1):
            self.loop.schedule(self.rec.bin_end(i), lambda i=i: self.sample_working_set(i))
        self.schedule_next_arrival()
        self.loop.run(self.end)
        self.sample_working_set(n - 1)
        return self.rec.build(
            offered_per_hour(cfg),
            cfg.cache_capacity_tokens,
            surge_start_s=cfg.surge_start_s,
            surge_end_s=cfg.surge_end_s,
            scenario=cfg.scenario,
            seed=cfg.seed,
        )


def simulate(config: SimConfig) -> RunSeries:
    """Simulate one run. Pure and deterministic in `config` (including its seed)."""
    if not isinstance(config, SimConfig):
        raise TypeError('simulate() needs a SimConfig')
    return _Model(config).run()
