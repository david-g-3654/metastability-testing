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
| Call service | Prefill of the uncached private tokens at `prefill_tokens_per_s`, then `output_tokens` decode steps. All steps of a call use one inter-token latency (ITL), fixed when the call starts: `itl_idle_s + (itl_full_s - itl_idle_s) * (busy/num_slots) ** itl_power`, where `busy` includes the call itself. ITL is computed once per call, not once per token. With the defaults, ITL is 0.02 s when idle, 0.0275 s at half occupancy, 0.050 s at about 79 % occupancy and 0.08 s at saturation. |
| Cache | The shared prefix (`shared_prefix_tokens`) is pinned and always hits. Each session holds a private prefix of whole `cache_block_tokens` blocks. A lookup at service start refreshes recency. When a non-final call completes, the session's entry becomes that call's private prompt. Room is made by trimming the least recently used session *tail-first, block by block*, then the next one. A call can therefore hit part of its prefix. An entry is released when its session ends or is removed. |
| Slowdown | `(completion - arrival) / reference`, so it includes the first-call wait. The reference is the session's own gaps plus, for each call, the service it would get unloaded (one busy slot) with a warm cache (the previous private prompt cached up to whole blocks and capacity). |
| Goodput | A departure with `slowdown <= slowdown_limit` and at least `itl_ok_fraction_min` of its decode steps at ITL `<= itl_slo_s`. |
| λref | `reference_rate_per_s = warm_critical_rate_per_s() = num_slots / warm session slot-seconds at itl_full_s`. This is the session rate at which a warm cache keeps every slot busy. It is reported but not used by the model. |

### Controls

- **(a) Kill** (`kill_surge_sessions_at_s`). The value must satisfy `surge_end_s <= value < duration_s`, and the config must have a surge. At that time, every live session that arrived in `[surge_start_s, surge_end_s)` is removed, whether it is queued, in service or in a gap. Its cache entry and working set are released. Freed slots are refilled from the purged queue, and stale events of removed sessions are ignored. Each removal is counted in `removed_per_hour` at the kill bin and never as a departure. A removed session that had not started is counted in `never_started_per_hour` at its arrival bin. At the end of a run, arrivals = departures + removed + live sessions (tested).
- **(b) Post-surge rate** (`post_surge_factor`, or `with_post_surge_rate`).

### Per-bin outputs

Bin `i` covers `[i*bin_s, (i+1)*bin_s)`. Counts are scaled by `3600/bin_s`.

- `offered_per_hour` is the schedule.
- `arrivals_per_hour` counts sessions that arrived in the bin.
- `departures_per_hour` counts sessions that completed in the bin.
- `goodput_per_hour` counts the departures that meet the goodput definition above.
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
| `itl_idle_s`, `itl_full_s`, `itl_power` | 0.02, 0.08, 3 | Ours. ITL is below 50 ms at healthy occupancy and above it at saturation. |
| `cache_capacity_tokens` | 1.2e7 | Ours. It sits above the healthy footprint and below the surge peak. |
| `cache_block_tokens` | 256 | Ours. |
| `slowdown_limit`, `itl_slo_s`, `itl_ok_fraction_min` | 4, 0.05, 0.95 | Goodput thresholds. |

λref = 0.2059 sessions/s (741/h). Every preset uses base rate 0.5 λref = 0.1029/s.

## Presets

All presets use `bin_s = 60`.

| Preset | Configuration | Why |
|---|---|---|
| `trapped` | Surge x5 over [1800, 2400) s, then the base rate again. 6000 s. | The surge pushes the private footprint past the cache. LRU then evicts exactly the sessions that are next in the FIFO queue. Calls run mostly cold, TTFT reaches minutes, and the backlog keeps the footprint above the cliff at the base rate. |
| `healthy` | Trapped without the surge. | Same workload, below the cliff. |
| `recovering` | Cache 1e9 (cannot thrash), surge [1800, 3000) s. 6000 s. | The backlog drains at the warm rate. The run ends mid-recovery: W1 is degraded, and W2 is either not degraded or has improved by at least 25 %. |
| `overloaded` | Cache 1e9, `surge_factor = post_surge_factor = 2.5`. | A permanent step at 1800 s to 1.25 λref. The queue grows while the hit rate stays at about 0.95, so it is overloaded with cache reuse retained, not trapped. |
| `kill_surge_sessions` | Trapped plus a kill at 3000 s. | |
| `post_surge_low` / `post_surge_high` | Trapped with post-surge arrivals at 0.1 / 0.2 λref. 15 000 s for both. | The drain at 0.1 λref takes 2 to 3 hours, so these runs are longer. |

Each run takes about 0.1 to 0.2 s: healthy 0.12, trapped 0.10, recovering 0.20, overloaded 0.20, kill 0.14, low 0.17, high 0.22.

## Measured values (seeds 0 / 1 / 2)

| Quantity | Value |
|---|---|
| Pre-trigger hit rate H0 | 0.952 / 0.951 / 0.953 |
| Trapped final-window hit rate | 0.304 / 0.321 / 0.306 (W1: 0.312 / 0.326 / 0.316) |
| Trapped final-window median TTFT | about 300 s. Goodput is 0 because ITL is above the SLO at saturation. |
| Trapped departures over the final two windows, d / λref | 0.136 / 0.180 / 0.144. That is below the post-surge arrival rate of 0.5 λref, so the trap is degraded, not dead. |
| Kill | At 3000 s (surge_end + 600 s). Median TTFT in the bin before the kill is about 177 s; in the kill bin, 10.7 / 9.4 / 3.6 s; from the next bin on, 1.2 s. Service is back within 60 to 120 s. The tested bound `KILL_RECOVERY_BOUND_S` is 300 s. |
| 0.1 λref post-surge | Recovers in every seed. The last degraded bin is at 10 000 to 13 400 s over seeds 0 to 5, so 2 to 3 hours after the surge. |
| 0.15 λref | Recovers, but only after 4 to 5.5 hours (checked over 30 000 s, seeds 0 to 5). |
| 0.2 λref post-surge | Stays trapped: hit rate about 0.24, TTFT about 3 min, and departures roughly equal to arrivals (a stationary trap). Over 30 000 s, 5 of seeds 0 to 5 stay trapped throughout; seed 3 escapes at about 26 900 s. This is a slow escape from a stationary trap, not a backlog that is still draining. |
| Threshold relation | 0.1 < d < 0.2 for each seed. This is priority (1), and it also mirrors the paper's 0.1 / 0.2 (priority (2)). d is below the paper's 0.20 to 0.31 band (priority (3) not met). |

In this model the measured d is lower than the arrival rate at which the trap stops draining, which lies between 0.15 and 0.2 λref. Under FIFO processor sharing, a growing population spreads call throughput over many partly finished sessions, so departures lag the call throughput. In the paper, d is at or above 0.2 while 0.2 λref stays trapped. That is a difference we do not reproduce.

## Deviations and limitations

- **Kill timing.** The paper's real-system kill (§3.3) happened at the end of the burst (minute 25). Ours is at `surge_end + 600 s`, because the simulated trap takes about 10 minutes after the surge to set in: the hit rate drops below H0 - 0.10 only then. In this model class, killing the surge cohort helps only while the sessions left alive (pre-surge plus post-surge arrivals) fit under the cliff. A much later kill would leave the trap in place.
- Short Poisson windows are noisy. For some seeds outside 0 to 2 (for example 5 and 7), the healthy tail's goodput / arrivals over one 20-minute window drops below 0.9. Departures lag arrivals in such a window; this is not a goodput failure, since the hit rate stays at 0.955 and TTFT at 1.2 s.
- No admission control, preemption or KV pinning of running requests. Prefill runs at a fixed per-slot rate, and decode slowdown is captured only through ITL.
