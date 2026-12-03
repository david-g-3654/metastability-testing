# The agent-session serving model: Poisson session arrivals, closed-loop
# sessions with growing context, num_slots servers behind one FIFO call queue,
# a partial-prefix cache with a hot shared prefix, and decode at an
# inter-token latency that rises with the number of calls decoding (calls still
# prefilling do not count). See docs/simulator.md.
import random
from collections import deque
from typing import Deque, Dict, List, Set

from trapdoor.series import RunSeries
from trapdoor.sim.cache import PrefixCache
from trapdoor.sim.config import SimConfig
from trapdoor.sim.engine import EventLoop
from trapdoor.sim.metrics import BinRecorder


class _Session:
    __slots__ = ('sid', 'arrival', 'turns', 'calls_done', 'ideal_s', 'private',
                 'started', 'submitted', 'in_surge', 'steps', 'ok_steps')

    def __init__(self, sid: int, arrival: float, turns: int, private: int,
                 in_surge: bool) -> None:
        self.sid = sid
        self.arrival = arrival
        self.turns = turns
        self.calls_done = 0
        self.ideal_s = 0.0
        self.private = private  # private prompt tokens of the next (or in-flight) call
        self.started = False  # has the first call started service?
        self.submitted = arrival  # submission time of the latest call
        self.in_surge = in_surge
        self.steps = 0  # decode steps so far
        self.ok_steps = 0  # of which at an ITL within the SLO


def offered_per_hour(config: SimConfig) -> List[float]:
    """Configured arrival rate averaged over each bin, in sessions/hour."""
    b = float(config.bin_s)
    return [config.mean_rate(i * b, (i + 1) * b) * 3600.0 for i in range(config.n_bins)]


class _Model:
    def __init__(self, config: SimConfig) -> None:
        cfg = config
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.loop = EventLoop()
        self.cache = PrefixCache(cfg.cache_capacity_tokens, cfg.shared_prefix_tokens,
                                 cfg.cache_block_tokens)
        self.rec = BinRecorder(cfg.bin_s, cfg.n_bins, cfg.slowdown_limit,
                               cfg.itl_slo_s, cfg.itl_ok_fraction_min)
        self.end = float(cfg.duration_s)
        self.segments = cfg.rate_segments()
        self.sessions = {}  # type: Dict[int, _Session]
        self.queue = deque()  # type: Deque[int]
        self.in_service = set()  # type: Set[int]
        # When each in-service call finishes prefill and starts decoding.
        self.decode_start = {}  # type: Dict[int, float]
        self.free_slots = cfg.num_slots
        self.next_sid = 0
        self.working_set = 0
        self.shared = cfg.shared_prefix_tokens
        self.unloaded_itl = cfg.itl_s(1)
        self.kill_at = cfg.kill_surge_sessions_at_s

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

    def in_surge_window(self, time: float) -> bool:
        cfg = self.cfg
        return cfg.has_surge and cfg.surge_start_s <= time < cfg.surge_end_s

    def on_arrival(self) -> None:
        cfg = self.cfg
        now = self.loop.now
        sid = self.next_sid
        self.next_sid += 1
        turns = self.rng.randint(cfg.turns_min, cfg.turns_max)
        session = _Session(sid, now, turns, cfg.initial_context_tokens,
                           self.in_surge_window(now))
        self.sessions[sid] = session
        self.working_set += self.shared + session.private
        self.rec.record_arrival(now)
        self.submit_call(sid)
        self.schedule_next_arrival()

    # -- server ----------------------------------------------------------------
    def submit_call(self, sid: int) -> None:
        session = self.sessions.get(sid)
        if session is None:
            return  # removed while in a gap: stale event
        session.submitted = self.loop.now
        if self.free_slots > 0:
            self.free_slots -= 1
            self.start_call(sid)
        else:
            self.queue.append(sid)

    def start_call(self, sid: int) -> None:
        cfg = self.cfg
        rec = self.rec
        session = self.sessions[sid]
        now = self.loop.now
        private = session.private
        cached_private = min(self.cache.lookup(sid), private)
        rec.record_call_start(now, self.shared + private, self.shared + cached_private)
        if not session.started:
            session.started = True
            rec.record_first_call_wait(now, now - session.arrival)
        # Batched decode speed depends on how many sequences are decoding, not on
        # slots busy recomputing evicted prefixes. Counted once, at call start.
        decode_start = self.decode_start
        decoding = 1 + sum(1 for other in self.in_service if decode_start[other] <= now)
        itl = cfg.itl_s(decoding)
        prefill = (private - cached_private) / cfg.prefill_tokens_per_s
        decode_start[sid] = now + prefill
        first_token = now + prefill + itl
        killed_first = (self.kill_at is not None and session.in_surge
                        and now < self.kill_at <= first_token)
        if not killed_first:
            rec.record_ttft(first_token, first_token - session.submitted)
        out = cfg.output_tokens
        session.steps += out
        if itl <= cfg.itl_slo_s:
            session.ok_steps += out
        # Unloaded warm reference: the previous prompt cached, one busy slot.
        warm_cached = 0
        if session.calls_done:
            warm_cached = min(self.cache.whole_blocks(private - cfg.context_growth_tokens),
                              self.cache.private_capacity)
        session.ideal_s += (private - warm_cached) / cfg.prefill_tokens_per_s \
            + out * self.unloaded_itl
        self.in_service.add(sid)
        self.loop.schedule(now + prefill + out * itl, lambda: self.on_call_done(sid))

    def release_slot(self) -> None:
        if self.queue:
            self.start_call(self.queue.popleft())
        else:
            self.free_slots += 1

    def on_call_done(self, sid: int) -> None:
        session = self.sessions.get(sid)
        if session is None:
            return  # removed while in service: stale event
        cfg = self.cfg
        now = self.loop.now
        self.in_service.discard(sid)
        self.decode_start.pop(sid, None)
        session.calls_done += 1
        if session.calls_done >= session.turns:
            self.working_set -= self.shared + session.private
            self.cache.release(sid)
            del self.sessions[sid]
            self.rec.record_departure(now, (now - session.arrival) / session.ideal_s,
                                      session.ok_steps / float(session.steps),
                                      session.arrival)
        else:
            self.cache.store(sid, session.private)
            session.private += cfg.context_growth_tokens
            self.working_set += cfg.context_growth_tokens
            gap = self.rng.expovariate(1.0 / cfg.gap_mean_s)
            session.ideal_s += gap
            self.loop.schedule(now + gap, lambda: self.submit_call(sid))
        self.release_slot()

    # -- control (a) -----------------------------------------------------------
    def kill_surge_sessions(self) -> None:
        """Remove every live session that arrived in the surge window."""
        now = self.loop.now
        victims = [sid for sid, s in self.sessions.items() if s.in_surge]
        if not victims:
            return
        freed = 0
        for sid in victims:
            session = self.sessions.pop(sid)
            self.working_set -= self.shared + session.private
            self.cache.release(sid)
            self.rec.record_removed(now)
            if not session.started:
                self.rec.record_never_started(session.arrival)
            if sid in self.in_service:
                self.in_service.discard(sid)
                self.decode_start.pop(sid, None)
                freed += 1
        sessions = self.sessions
        self.queue = deque(sid for sid in self.queue if sid in sessions)
        for _ in range(freed):
            self.release_slot()

    # -- run -----------------------------------------------------------------
    def sample_working_set(self, i: int) -> None:
        self.rec.record_working_set(i, self.working_set)

    def run(self) -> RunSeries:
        cfg = self.cfg
        n = cfg.n_bins
        # Samplers and the kill go in first so, at the same instant, they run
        # before any other event: a sample is the state at the end of bin i.
        for i in range(n - 1):
            self.loop.schedule(self.rec.bin_end(i), lambda i=i: self.sample_working_set(i))
        if self.kill_at is not None:
            self.loop.schedule(self.kill_at, self.kill_surge_sessions)
        self.schedule_next_arrival()
        self.loop.run(self.end)
        self.sample_working_set(n - 1)
        for session in self.sessions.values():
            if not session.started:
                self.rec.record_never_started(session.arrival)
        ref = cfg.reference_rate_per_s
        return self.rec.build(
            offered_per_hour(cfg),
            cfg.cache_capacity_tokens,
            surge_start_s=cfg.surge_start_s,
            surge_end_s=cfg.surge_end_s,
            reference_rate_per_hour=None if ref is None else ref * 3600.0,
            kill_surge_sessions_at_s=cfg.kill_surge_sessions_at_s,
            scenario=cfg.scenario,
            seed=cfg.seed,
        )


def simulate(config: SimConfig) -> RunSeries:
    """Simulate one run. Pure and deterministic in `config` (including its seed)."""
    if not isinstance(config, SimConfig):
        raise TypeError('simulate() needs a SimConfig')
    return _Model(config).run()
