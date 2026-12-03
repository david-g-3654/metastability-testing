# Simulator (`trapdoor.sim`)

A small, deterministic discrete-event simulator of agent sessions that share a
prefix (KV) cache. It can inject a surge and apply two controls. It produces a
`trapdoor.series.RunSeries` (SEAM 1), which the trap classifier reads.

**This simulator is uncalibrated and qualitative.** It is not fitted to any
engine, GPU or trace. It shows that a closed-loop, growing-context workload
behind a partial-prefix LRU cache can fall into a self-sustaining trap that is
*degraded, not dead*, in the sense of Lu et al. (arXiv 2611.02543, §7.1). Every
number below follows from parameters we chose. Do not quote them as results.

## API (SEAM 2)

```python
from trapdoor.sim import (INTERVENTIONS, KILL_RECOVERY_BOUND_S, POST_SURGE_HIGH_FRACTION,
                          POST_SURGE_LOW_FRACTION, SCENARIOS, SimConfig, intervention,
                          scenario, simulate, with_post_surge_rate)
```

- `SCENARIOS == ('healthy', 'recovering', 'overloaded', 'trapped')`. `scenario(name, seed)` returns the preset `SimConfig`.
- `INTERVENTIONS == ('kill_surge_sessions', 'post_surge_low', 'post_surge_high')`. `intervention(name, seed)` returns the trapped preset with one control applied.
- Both functions raise `ValueError` for an unknown name, and the message lists the valid names.
- `with_post_surge_rate(config, f)` sets `post_surge_factor = f * reference_rate_per_s / base_rate_per_s`. It raises `ValueError` when the config has no surge or no `reference_rate_per_s`.
- `simulate(config)` is pure and deterministic. It copies the surge window, `slowdown_limit`, `itl_slo_s`, `itl_ok_fraction_min`, `reference_rate_per_s * 3600`, `kill_surge_sessions_at_s`, `scenario` and `seed` into the series.
- `KILL_RECOVERY_BOUND_S = 300.0`, `POST_SURGE_LOW_FRACTION = 0.1`, `POST_SURGE_HIGH_FRACTION = 0.2`.

## Model

| Part | Semantics |
|---|---|
| Arrivals | Poisson with a piecewise-constant rate: `base_rate_per_s`, times `surge_factor` in `[surge_start_s, surge_end_s)`, and times `post_surge_factor` from `surge_end_s` on. When a draw crosses a rate boundary, it is redrawn from the boundary. This is exact because the exponential is memoryless. |
| Session | `randint(turns_min, turns_max)` calls. Call `k` (counting from 0) sends the shared prefix plus a private context of `initial_context_tokens + k * context_growth_tokens`. An exponential think/tool gap with mean `gap_mean_s` separates consecutive calls. The first call is submitted on arrival. |
| Server | `num_slots` slots fed by one FIFO queue of calls. First calls and continuation calls share the queue. |
| Call service | Prefill of the uncached private tokens at `prefill_tokens_per_s`, then `output_tokens` decode steps. All steps of a call use one inter-token latency (ITL), fixed when the call starts: `itl_idle_s + (itl_full_s - itl_idle_s) * (decoding/num_slots) ** itl_power`, where `decoding` counts the call itself plus the in-service calls that have finished prefill. Calls still prefilling (for example recomputing an evicted prefix) do not slow decode. ITL is computed once per call, not once per token, and the decoding count is taken at call start, not at the call's own decode start. With the defaults, ITL is 0.02 s when idle, 0.035 s with 16 calls decoding, crosses 50 ms at 21 decoding calls, and is 0.14 s with all 32 decoding. |
| Cache | The shared prefix (`shared_prefix_tokens`) is pinned and always hits. Each session holds a private prefix of whole `cache_block_tokens` blocks. A lookup at service start refreshes recency. When a non-final call completes, the session's entry becomes that call's private prompt. Room is made by trimming the least recently used session *tail-first, block by block*, then the next one. A call can therefore hit part of its prefix. An entry is released when its session ends or is removed. |
| Slowdown | `(completion - arrival) / reference`, so it includes the first-call wait. The reference is the session's own gaps plus, for each call, the service it would get unloaded (one busy slot) with a warm cache (the previous private prompt cached up to whole blocks and capacity). |
| Goodput | A departure with `slowdown <= slowdown_limit` and at least `itl_ok_fraction_min` of its decode steps at ITL `<= itl_slo_s`. |
| λref | `reference_rate_per_s = warm_critical_rate_per_s() = num_slots / warm session slot-seconds at warm_saturation_itl_s()`. This is the session rate at which a warm cache keeps every slot busy. At saturation only the decoding share of slots sets the ITL, and that share depends on the ITL, so `warm_saturation_itl_s()` solves the fixed point by bisection. The mean number of decoding calls is a real number and is not rounded (an earlier version rounded it, which put λref 7 % low). It is an analytic estimate of the paper's λref (the steady-state overload rate without a surge); see "λref scale" below for how it compares with the measured overload rate. It is reported but not used by the model. |

### Controls

- **(a) Kill** (`kill_surge_sessions_at_s`). The value must satisfy `surge_end_s <= value < duration_s`, and the config must have a surge. At that time, every live session that arrived in `[surge_start_s, surge_end_s)` is removed, whether it is queued, in service or in a gap. Its cache entry and working set are released. Freed slots are refilled from the purged queue, and stale events of removed sessions are ignored. Each removal is counted in `removed_per_hour` at the kill bin and never as a departure. A removed session that had not started is counted in `never_started_per_hour` at its arrival bin. At the end of a run, arrivals = departures + removed + live sessions (tested).
- **(b) Post-surge rate** (`post_surge_factor`, or `with_post_surge_rate`).

### Per-bin outputs

Bin `i` covers `[i*bin_s, (i+1)*bin_s)`. Counts are scaled by `3600/bin_s`.

- `offered_per_hour` is the schedule.
- `arrivals_per_hour` counts sessions that arrived in the bin.
- `departures_per_hour` counts sessions that completed in the bin.
- `goodput_per_hour` counts the departures that meet the goodput definition above.
- `departures_by_arrival_per_hour` and `goodput_by_arrival_per_hour` charge the same departures to the bin the session **arrived** in. They are the arrival cohorts behind the paper's goodput measure (§3.2: sessions arriving in the hour after the surge, against the same hour of a no-surge control). A session still live at run end, or removed, counts in neither, so a run must last long enough for the cohort to finish. `trapdoor.series.cohort_goodput(series, start_s, end_s)` sums the cohort over whole bins. These two fields are optional in `RunSeries` (None when a producer does not record them); the simulator always fills them.
- `removed_per_hour` counts sessions removed by the kill.
- `hit_rate` is cached tokens over prompt tokens for calls that start in the bin. The shared prefix counts as cached. It is `None` when no call starts in the bin.
- `working_set_tokens` is W = N * c_mean at the end of the bin: the sum of full context (shared + private) over live sessions. It counts the shared prefix once per session, so it overstates what the cache holds by (N-1) × `shared_prefix_tokens`.

**Our attribution choices, not the paper's:**

- A TTFT sample (call submission to first token = queue wait + prefill + one ITL) goes in the bin of the first token. A call whose session is killed before its first token gives no sample.
- A first-call wait sample (arrival to first service start) goes in the bin where the first call starts.
- "Never started" means the first call had not started by the end of the run or by removal, and it is charged to the arrival bin.

Determinism: one `random.Random(seed)` and integer session ids. Events are ordered by `(time, sequence)`. Bin samplers and the kill are scheduled before anything else, so at a shared instant they run first.

Modules:

- `engine.py`: the heapq event loop. It stands in for SimPy, which is not a dependency.
- `cache.py`: `PrefixCache`.
- `config.py`: `SimConfig` and its validation, ITL curve and λref.
- `metrics.py`: `BinRecorder`.
- `model.py`: `simulate`.
- `scenarios.py`: presets and interventions.

### Validation

`SimConfig` raises `ValueError` for any of these:

- non-positive or non-finite rates, factors, prefill rate, ITLs, `itl_power`, gap, capacity, `slowdown_limit` or `itl_slo_s`
- `itl_full_s < itl_idle_s`
- `itl_ok_fraction_min` outside [0, 1]
- non-int or out-of-range counts, or `turns_max < turns_min`
- `shared_prefix_tokens >= cache_capacity_tokens`
- a duration, surge start or surge end that is not a multiple of `bin_s`
- a surge that has only one bound or lies outside `[0, duration_s]`
- a segment rate that underflows to 0 or overflows to infinity
- `reference_rate_per_s <= 0` or non-finite
- a kill time without a surge or outside `[surge_end_s, duration_s)`

`output_tokens >= 1` and `itl_idle_s > 0` make every reference time positive, so slowdown is always defined.

## Parameters (defaults = every preset's workload)

| Field | Value | Note |
|---|---|---|
| `turns_min`, `turns_max` | 10, 50 | Ours. Variable lengths matter: in the trap, short sessions still finish, so departures stay above 0. |
| `shared_prefix_tokens` | 24 000 | Ours. The paper does not say why the trapped hit rate settles near 0.3. Here a hot shared prefix sets that floor. |
| `initial_context_tokens`, `context_growth_tokens` | 8 000, 4 000 | Ours. The warm hit rate is about 0.95. |
| `output_tokens` | 50 | Ours. |
| `gap_mean_s` | 30 | Ours. Healthy sessions last about 15 to 25 min. |
| `num_slots` | 32 | Ours. |
| `prefill_tokens_per_s` | 3 500 | Ours. This is an effective per-slot rate. It sets the cold/warm ratio, which sets the trapped departure rate. |
| `itl_idle_s`, `itl_full_s`, `itl_power` | 0.02, 0.14, 3 | Ours. ITL is below 50 ms at healthy load and above it when a warm system saturates (about 0.070 s at the fixed point). `itl_full_s` was chosen against the rounded λref (761.6/h). With the rounding fixed, λref is 817.2/h; we kept 0.14 and re-checked every preset (see docs/sweep.md) rather than retune it. |
| `cache_capacity_tokens` | 1.2e7 | Ours. It sits above the healthy footprint and below the surge peak. |
| `cache_block_tokens` | 256 | Ours. |
| `slowdown_limit`, `itl_slo_s`, `itl_ok_fraction_min` | 4, 0.05, 0.95 | Goodput thresholds. |

λref = 0.2270 sessions/s (817.2/h). Every preset uses base rate 0.5 λref = 0.1135/s.

### λref scale

The paper's λref is the overload rate measured without a surge, and its runs
start at half of it. Ours is the same kind of quantity (an overload rate, not
the pre-surge rate), but computed analytically. Measured with a cache too large
to thrash and arrivals well above λref, call throughput with every slot busy
is 1.00 to 1.01 times λref (seeds 0 to 2). **So λref matches the model's capacity.** The 10 to
13 % gap reported earlier came from rounding the decoder count in the fixed
point.

Overload just above λref takes hours to show, because the queue grows slowly.
At 1.03 λref, 2 of 6 seeds end overloaded in a 12 000 s run and 5 of 6 in a
72 000 s run (the sixth is labelled recovering). From 1.15 λref every
seed is overloaded within 12 000 s. A label near λref therefore depends on the
run length as much as on the rate. `python3 scripts/measure_lref.py` reproduces
both measurements (about 30 s).

## Presets

All presets use `bin_s = 60`.

| Preset | Configuration | Why |
|---|---|---|
| `trapped` | Surge x5 over [1800, 2400) s, then the base rate again. 6000 s. | The surge pushes the private footprint past the cache. LRU then evicts exactly the sessions that are next in the FIFO queue. Calls run mostly cold, TTFT reaches minutes, and the backlog keeps the footprint above the cliff at the base rate. |
| `healthy` | Trapped without the surge. | Same workload, below the cliff. |
| `recovering` | Cache 1e9 (cannot thrash), surge [1800, 3000) s. 6000 s. | The backlog drains at the warm rate. The run ends mid-recovery: W1 is degraded, and W2 is either not degraded or has improved by at least 25 %. |
| `overloaded` | Cache 1e9, `surge_factor = post_surge_factor = 2.8`. | A permanent step at 1800 s to 1.4 λref, far enough above capacity that the queue builds within the 6000 s run (just above λref it takes hours, see "λref scale"). The multiplier was set against the rounded λref; it still gives `overloaded` on all 50 sweep seeds. The queue grows while the hit rate stays at about 0.95, so it is overloaded with cache reuse retained, not trapped. |
| `kill_surge_sessions` | Trapped plus a kill at 3000 s. | |
| `post_surge_low` / `post_surge_high` | Trapped with post-surge arrivals at 0.1 / 0.2 λref. 15 000 s for both. | The drain at 0.1 λref takes 2 to 3 hours, so these runs are longer. |

Each run takes about 0.1 to 0.3 s: healthy 0.16, trapped 0.13, recovering 0.32, overloaded 0.28, kill 0.17, low 0.22, high 0.25.

## Measured values (seeds 0 / 1 / 2)

| Quantity | Value |
|---|---|
| Pre-trigger hit rate H0 | 0.952 / 0.951 / 0.951 |
| Trapped final-window hit rate (W1 / W2) | 0.307 / 0.299, 0.312 / 0.304, 0.305 / 0.301 |
| Trapped departures over the final two windows, d / λref | 0.167 / 0.182 / 0.169. That is below the post-surge arrival rate of 0.5 λref, so the trap is degraded, not dead. |
| Trapped goodput, paper's measure | **0.** Of the sessions arriving in [2400, 6000) s (382 / 393 / 397), none completes good by 14 400 s; the no-surge control's same hour is all good (428 / 420 / 408). 134 / 137 / 132 of the trapped cohort complete, and every one misses the slowdown limit; none misses the ITL SLO. The paper's SGLang run kept about 12 % (17 vs 138 sessions/h, §3.2). This is a known gap (see below). |
| Trapped goodput by departure time | Not the paper's measure, and not comparable with its 12 %. In the final windows of the 6000 s preset it is 66 / 33, 84 / 24, 90 / 15 sessions/h, from sessions that arrived before or early in the trap. Over a longer run (seed 0) it falls window by window from 2400 s: 108, 66, 33, 18, 6, then 0 from about 8 400 s on. |
| Trap onset | The hit rate falls 0.10 below H0 2 to 3 minutes before the surge ends; at surge end median TTFT is already 26 to 46 s (the paper: about 9 s at minute 25, §3.3). |
| Left alone (40 020 s runs) | The last surge session leaves at about 33 700 s (seed 0), and the number of live base sessions keeps rising after that (2 613 to 3 056 at seed 0). The trap sustains itself without the surge cohort (tested for seeds 0 to 2). |
| Kill | At 3000 s (surge_end + 600 s). Median TTFT is about 160 to 170 s in the bin before the kill, 1.2 to 14 s in the kill bin itself, and 1.2 s from the next bin on. The tested bound `KILL_RECOVERY_BOUND_S` is 300 s. A kill at the end of the burst (2400 s), as in the paper, also recovers at once for seeds 0 to 2. |
| 0.1 λref post-surge | Recovers in every seed. The last degraded bin is at 10 680 to 12 600 s, so 2.3 to 2.8 hours after the surge. |
| 0.15 λref | The label depends on run length. In a 15 000 s run, 5 of 6 seeds are trapped; in a 30 000 s run, all 6 recover (last degraded bin at 12 900 to 19 680 s). |
| 0.2 λref post-surge | Trapped for seeds 0 to 5 in a 30 000 s run. |
| Threshold relation | 0.1 < d < 0.2 for each seed. This is priority (1), and it also mirrors the paper's 0.1 / 0.2 (priority (2)). d is below the paper's 0.20 to 0.31 band (priority (3) not met). |

In this model the measured d is at or just below the arrival rate at which the trap stops draining, which lies between 0.15 and 0.2 λref. Under FIFO processor sharing, a growing population spreads call throughput over many partly finished sessions, so departures lag the call throughput. In the paper, d is at or above 0.2 while 0.2 λref stays trapped. That is a difference we do not fully reproduce.

## Deviations and limitations

- **Kill timing.** The paper's real-system kill (§3.3) happened at the end of the burst (minute 25). The `kill_surge_sessions` intervention kills at `surge_end + 600 s`; a kill at surge end also recovers here (see the table). In this model class, killing the surge cohort helps only while the sessions left alive (pre-surge plus post-surge arrivals) fit under the cliff. A much later kill would leave the trap in place.
- **Trap onset is faster than the paper's.** The trap forms during the surge here (TTFT 29 to 51 s at surge end, against about 9 s in the paper).
- **Trapped goodput is 0 by the paper's measure** (a known gap). Every session arriving after the surge misses the slowdown limit, where the paper's real run kept about 12 % of the control. The trap here is deeper than the paper's: departures fall to about a third of arrivals, so the backlog and the waits grow without bound. `test_trapped_cohort_keeps_some_goodput` is a strict xfail that records this; it will fail once the model keeps some goodput, as a prompt to update this page. We are not tuning toward 12 % until there is real-system data to tune against.
- **λref is analytic.** It matches the measured capacity, but overload just above it takes hours to show, so labels near λref depend on run length (see "λref scale").
- **No chunked-prefill interference.** Calls that are prefilling do not slow decode at all. In a real engine that mixes prefill and decode in one batch, prefill raises ITL, so the ITL half of goodput is optimistic here. It does not matter for the trapped cohort, which already fails on slowdown.
- Short Poisson windows are noisy: sessions last 15 to 25 minutes, so in a single 20-minute window departures can differ from arrivals by about 20 %. The healthy regime test therefore checks goodput against departures in the final window and departures against arrivals from 1800 s to the end, rather than goodput against arrivals in one window.
- No admission control, preemption or KV pinning of running requests. Prefill runs at a fixed per-slot rate, and decode slowdown is captured only through ITL.
