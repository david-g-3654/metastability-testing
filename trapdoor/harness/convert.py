# Turn one inference-perf run of a Protocol into a RunSeries the classifier
# reads. Stdlib only.
#
# Inputs, all from the run's report directory: per_request_lifecycle_metrics.json
# (one entry per model call), per_session_lifecycle_metrics.json (one per
# session) and stage_0_session_lifecycle_metrics.json (for the stage start).
# Every per-request time is on the load generator's perf_counter clock;
# subtracting stage_metadata.start_perf_counter puts it on stage time t, the
# clock the Protocol's schedule is written in.
#
# Where the engine cannot be observed from the client, a field is measured as
# close to the simulator's definition as the client allows; docs/harness.md
# lists each one.
import json
import math
import os
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from trapdoor.harness.protocol import Protocol
from trapdoor.series import RunSeries

PER_REQUEST = 'per_request_lifecycle_metrics.json'
PER_SESSION = 'per_session_lifecycle_metrics.json'
STAGE_SESSIONS = 'stage_0_session_lifecycle_metrics.json'


@dataclass
class Call:
    start: float  # stage seconds
    end: float
    first_token: Optional[float]  # stage seconds; None if the call never produced one
    prompt_tokens: Optional[int]
    cached_tokens: Optional[int]
    itls: Tuple[float, ...]
    ok: bool


@dataclass
class Session:
    session_id: str
    arrival: float  # stage seconds
    calls: List[Call] = field(default_factory=list)
    num_events: Optional[int] = None
    completed: bool = False
    # Ended without completing (a call failed); not truncated by the deadline.
    failed: bool = False


def _load_json(path: str) -> object:
    with open(path) as f:
        return json.load(f)


def _usage(entry: dict) -> Tuple[Optional[int], Optional[int]]:
    """(prompt_tokens, cached_tokens) from the server's usage; cached is None when not reported."""
    info = entry.get('info') or {}
    usage = (info.get('response_metrics') or {}).get('server_usage') or {}
    prompt = usage.get('prompt_tokens')
    details = usage.get('prompt_tokens_details') or {}
    cached = details.get('cached_tokens')
    prompt_i = int(prompt) if prompt is not None else None
    if cached is None or prompt_i is None or prompt_i <= 0:
        return prompt_i, None
    return prompt_i, min(max(int(cached), 0), prompt_i)


def _call(entry: dict, origin: float) -> Call:
    metrics = entry.get('computed_metrics') or {}
    start = float(entry['start_time']) - origin
    ttft = metrics.get('time_to_first_token')
    prompt, cached = _usage(entry)
    if prompt is None and metrics.get('input_tokens') is not None:
        prompt = int(metrics['input_tokens'])
    itls = tuple(float(x) for x in (metrics.get('inter_token_latencies') or ()))
    return Call(
        start=start,
        end=float(entry['end_time']) - origin,
        first_token=start + float(ttft) if ttft is not None else None,
        prompt_tokens=prompt,
        cached_tokens=cached,
        itls=itls,
        ok=not entry.get('error'),
    )


def load_sessions(run_dir: str) -> Tuple[List[Session], float]:
    """Sessions of the run, with every time on stage seconds, and the stage length the run reports."""
    stage = _load_json(os.path.join(run_dir, STAGE_SESSIONS))
    meta = stage.get('stage_metadata') or {}
    origin = meta.get('start_perf_counter')
    if origin is None:
        raise ValueError('%s has no stage_metadata.start_perf_counter: the run was made by an inference-perf '
                         'without the session-arrivals patch, so its requests cannot be placed on stage time'
                         % STAGE_SESSIONS)
    origin = float(origin)

    by_id: Dict[str, Session] = {}
    for entry in _load_json(os.path.join(run_dir, PER_REQUEST)):
        sid = entry.get('session_id')
        if sid is None:
            continue
        # Every request of a session carries the session's dispatch as scheduled_time.
        arrival = float(entry['scheduled_time']) - origin
        session = by_id.get(sid)
        if session is None:
            session = by_id[sid] = Session(sid, arrival)
        session.arrival = min(session.arrival, arrival)
        session.calls.append(_call(entry, origin))

    # Sessions with no request in the report (dispatched, nothing sent) appear only
    # here, timed by wall clock. Map wall clock onto perf_counter by the offset the
    # sessions seen in both reports share.
    records = _load_json(os.path.join(run_dir, PER_SESSION))
    if isinstance(records, dict):
        records = records.get('sessions') or records.get('per_session') or []
    offsets = [by_id[r['session_id']].arrival - float(r['start_time'])
               for r in records if r.get('session_id') in by_id and r.get('start_time') is not None]
    wall_to_stage = statistics.median(offsets) if offsets else None
    for record in records:
        sid = record.get('session_id')
        if sid is None:
            continue
        session = by_id.get(sid)
        if session is None:
            if wall_to_stage is None or record.get('start_time') is None:
                continue
            session = by_id[sid] = Session(sid, float(record['start_time']) + wall_to_stage)
        session.num_events = record.get('num_events')
        session.completed = (record.get('success') is True and not record.get('truncated')
                             and record.get('num_events_completed') == record.get('num_events'))
        session.failed = record.get('success') is False and not record.get('truncated')
    for session in by_id.values():
        session.calls.sort(key=lambda c: c.start)
    actual = meta.get('actual_duration')
    return list(by_id.values()), float(actual) if actual is not None else math.nan


def unloaded_session_s(session: Session, unloaded_call_s: float) -> float:
    """A session's time on an idle engine: its think gaps as replayed, plus unloaded_call_s per call.

    The gap before call k+1 is the time from the end of call k to the start of
    call k+1 as the client saw it, which is the configured think time as long
    as worker_max_concurrency never makes a ready call wait on the client.
    """
    gaps = sum(max(0.0, b.start - a.end) for a, b in zip(session.calls, session.calls[1:]))
    calls = session.num_events if session.num_events else len(session.calls)
    return gaps + calls * unloaded_call_s


def _bin(t: float, bin_s: float, n: int) -> Optional[int]:
    if t < 0:
        return None
    i = int(t // bin_s)
    return i if i < n else None


def run_series(sessions: Sequence[Session], protocol: Protocol, *, cache_capacity_tokens: float,
               unloaded_call_s: float, bin_s: float = 60.0, slowdown_limit: float = 4.0,
               itl_slo_s: float = 0.05, itl_ok_fraction_min: float = 0.95) -> RunSeries:
    """Bin the sessions of one run into a RunSeries on the Protocol's clock."""
    if not unloaded_call_s > 0:
        raise ValueError('unloaded_call_s must be positive')
    n = int(round(protocol.duration_s / bin_s))
    if n < 1 or abs(n * bin_s - protocol.duration_s) > 1e-6:
        raise ValueError('the protocol duration must be a whole number of bins')
    scale = 3600.0 / bin_s

    arrivals = [0.0] * n
    never_started = [0.0] * n
    departures = [0.0] * n
    goodput = [0.0] * n
    departures_by_arrival = [0.0] * n
    goodput_by_arrival = [0.0] * n
    cached = [0] * n
    prompt = [0] * n
    has_cache_info = [False] * n
    ttft: List[List[float]] = [[] for _ in range(n)]
    first_wait: List[List[float]] = [[] for _ in range(n)]
    # Working set: at each bin end, prompt tokens of each live session's latest call.
    working_set = [0.0] * n

    for s in sessions:
        a = _bin(s.arrival, bin_s, n)
        if a is not None:
            arrivals[a] += scale
        first = s.calls[0] if s.calls else None
        if first is None or first.first_token is None:
            if a is not None:
                never_started[a] += scale
        else:
            b = _bin(first.first_token, bin_s, n)
            if b is not None:
                first_wait[b].append(first.first_token - s.arrival)
        for call in s.calls:
            if call.first_token is not None:
                b = _bin(call.first_token, bin_s, n)
                if b is not None:
                    ttft[b].append(call.first_token - call.start)
            b = _bin(call.start, bin_s, n)
            if b is not None and call.prompt_tokens:
                prompt[b] += call.prompt_tokens
                if call.cached_tokens is not None:
                    cached[b] += call.cached_tokens
                    has_cache_info[b] = True
        end = max((c.end for c in s.calls), default=None)
        if s.completed and end is not None:
            slowdown = (end - s.arrival) / unloaded_session_s(s, unloaded_call_s)
            itls = [x for c in s.calls for x in c.itls]
            itl_ok = sum(1 for x in itls if x <= itl_slo_s) / len(itls) if itls else 1.0
            good = slowdown <= slowdown_limit and itl_ok >= itl_ok_fraction_min
            d = _bin(end, bin_s, n)
            if d is not None:
                departures[d] += scale
                if good:
                    goodput[d] += scale
            if a is not None:
                departures_by_arrival[a] += scale
                if good:
                    goodput_by_arrival[a] += scale
        # A session holds context until it completes or fails; a truncated one until run end.
        live_until = end if (s.completed or s.failed) and end is not None else math.inf
        for i in range(n):
            t_end = (i + 1) * bin_s
            if s.arrival <= t_end < live_until:
                started = [c for c in s.calls if c.start <= t_end and c.prompt_tokens]
                if started:
                    working_set[i] += started[-1].prompt_tokens or 0

    hit_rate: List[Optional[float]] = [
        cached[i] / prompt[i] if has_cache_info[i] and prompt[i] > 0 else None for i in range(n)]
    return RunSeries(
        bin_s=bin_s,
        t=tuple(i * bin_s for i in range(n)),
        offered_per_hour=tuple(protocol.mean_rate(i * bin_s, (i + 1) * bin_s) * 3600.0 for i in range(n)),
        arrivals_per_hour=tuple(arrivals),
        never_started_per_hour=tuple(never_started),
        departures_per_hour=tuple(departures),
        goodput_per_hour=tuple(goodput),
        removed_per_hour=tuple([0.0] * n),
        hit_rate=tuple(hit_rate),
        ttft_s=tuple(tuple(x) for x in ttft),
        first_call_wait_s=tuple(tuple(x) for x in first_wait),
        working_set_tokens=tuple(working_set),
        cache_capacity_tokens=cache_capacity_tokens,
        surge_start_s=protocol.surge_start_s,
        surge_end_s=protocol.surge_end_s,
        slowdown_limit=slowdown_limit,
        itl_slo_s=itl_slo_s,
        itl_ok_fraction_min=itl_ok_fraction_min,
        reference_rate_per_hour=protocol.reference_rate_per_s * 3600.0,
        scenario=protocol.scenario,
        seed=protocol.seed,
        departures_by_arrival_per_hour=tuple(departures_by_arrival),
        goodput_by_arrival_per_hour=tuple(goodput_by_arrival),
    )


def convert_run(run_dir: str, protocol: Protocol, **kwargs: float) -> RunSeries:
    sessions, _ = load_sessions(run_dir)
    return run_series(sessions, protocol, **kwargs)
