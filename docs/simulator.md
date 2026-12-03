# Simulator (`trapdoor.sim`)

A small, deterministic discrete-event simulator of agent sessions sharing a
prefix (KV) cache, with surge injection. It produces a `trapdoor.series.RunSeries`
that the trap classifier consumes.

**This simulator is uncalibrated and qualitative.** It shows that a
closed-loop, growing-context workload behind an LRU prefix cache *can* fall
into a self-sustaining trap after a short surge. It is not fitted to any
engine, GPU or trace. The location of the cache cliff, the size of the trap
and every other number it produces follow from the parameters chosen below.
Do not quote any of them as a result.

## API

```python
from trapdoor.sim import SCENARIOS, SimConfig, scenario, simulate

series = simulate(scenario('trapped', seed=0))   # -> RunSeries
```

- `SCENARIOS == ('healthy', 'recovering', 'overloaded', 'trapped')`
- `scenario(name, seed=0) -> SimConfig`. Unknown names raise `ValueError`.
- `simulate(config) -> RunSeries` is pure and deterministic. It sets
  `RunSeries.scenario` and `.seed` from the config.
- `SimConfig` is a frozen dataclass. `__post_init__` raises `ValueError` for
  non-positive rates, capacities or factors, bad turn counts, a surge with only
  one bound, a surge outside `[0, duration_s]`, durations or surge times
  that are not multiples of `bin_s`, a segment rate (`base_rate_per_s` times
  a factor) that underflows to 0 or overflows to infinity, and
  `decode_s == 0` with `initial_context_tokens == 0` (a one-call session
  would have an ideal time of 0, so its slowdown would be undefined).

## Model

| Part | Semantics |
|---|---|
| Arrivals | Poisson with a piecewise-constant rate: `base_rate_per_s`, times `surge_factor` inside `[surge_start_s, surge_end_s)`, times `post_surge_factor` from `surge_end_s` on. When a draw crosses a rate boundary it is discarded and redrawn from the boundary, which is exact because the exponential is memoryless. |
| Session | `randint(turns_min, turns_max)` calls. Call `k` (from 0) has a prompt of `initial_context_tokens + k * context_growth_tokens`. An exponential think/tool gap with mean `gap_mean_s` separates consecutive calls. The first call is submitted on arrival. |
| Server | `num_slots` parallel slots fed by one FIFO queue of calls. |
| Service time | `(prompt - cached) / prefill_tokens_per_s + decode_s`. `cached` is the length of the session's cache entry when service starts. |
| Cache | One shared `PrefixCache` with capacity in tokens and one entry per session. The lookup at service start refreshes recency. When a non-final call completes, the entry is replaced by that call's whole prompt, which is the next call's prefix. Whole entries are evicted least-recently-used first. An entry larger than the cache is not stored. The entry is released when the session completes. |
| Slowdown | `(completion - arrival) / ideal`. `ideal` is the session's own gaps plus the service times it would have had with no queueing and a warm cache (each call finds its previous prompt cached). |

Per-bin outputs (bin `i` covers `[i*bin_s, (i+1)*bin_s)`):

- `offered_per_hour`: the configured rate averaged over the bin, times 3600.
  This is the schedule, not a count.
- `arrivals_per_hour` and `goodput_per_hour`: counts times `3600 / bin_s`.
  Goodput counts sessions that complete in the bin with `slowdown <= slowdown_limit`.
  Sessions still running at the end of the run are not counted.
- `hit_rate`: cached tokens divided by prompt tokens, over calls whose service
  starts in the bin. It is `None` if no call starts in the bin.
- `working_set_tokens`: the sum of current context (the next or in-flight
  prompt) over live sessions at the end of the bin. Live sessions include
  sessions still queued for their first call.

Determinism: one `random.Random(seed)` and integer session ids. Events are
ordered by `(time, sequence number)`. Nothing uses wall-clock time, global
random state or hash ordering. Working-set samplers are scheduled before
anything else, so a sample at a bin edge runs before other events at that
instant.

Modules:

- `engine.py`: `EventLoop` with `schedule`, `schedule_in`, `now` and `run(until)`. `run(until)` processes events strictly before `until`.
- `cache.py`: `PrefixCache`.
- `config.py`: `SimConfig`.
- `metrics.py`: `BinRecorder`, which builds the `RunSeries`.
- `model.py`: `simulate`.
- `scenarios.py`: the presets.

## Deviation from the blueprint

The blueprint (TRAPDOOR.md) names SimPy. This slice uses a small `heapq` event
loop instead. SimPy is not installed here, and the package has no third-party
runtime dependencies. The model needs only timed callbacks, so it uses no
processes or resources.

## Fluid sketch

Let `rho` be base utilisation with a warm cache and `r` the ratio of miss to
hit service time. If the working set `W` exceeds the capacity `C` and
evictions were random, the miss fraction would be about `m = 1 - C/W`. Then
utilisation is about `rho * (1 + (r - 1) m)`, which reaches 1 at
`m* = (1/rho - 1)/(r - 1)`. Beyond that point the queue grows, sessions live
longer, `W` grows, misses grow, and the collapse sustains itself. It persists
after the surge if the fully cold system cannot keep up with the base rate,
roughly when `rho * r > 1`.

With the preset numbers:

- Warm session work = first call `4000/9000 + 0.8` plus 15 x `2000/9000 + 0.8`, about 16.6 slot-seconds.
- `rho = 0.5 * 16.6 / 16 ≈ 0.52`.
- Average cold call ≈ `19000/9000 + 0.8 ≈ 2.9 s` against a warm call of ≈ 1.0 s, so `r ≈ 2.8`.
- `rho * r ≈ 1.45 > 1`. Fully cold, the server completes about 0.35 sessions/s, which is less than the base 0.5/s.

The fluid estimate puts the cliff near `W ≈ 2.2 C`. The simulated cliff is
sharper and earlier because LRU with cyclic per-session access thrashes almost
completely once `W` exceeds `C`. In the trapped runs the per-bin hit rate is
about 0.89 below `W/C = 1` and falls to 0 by `W/C ≈ 2.5`. The end-of-bin `W`
also lags the hits measured within the bin. Both cliffs come from these
parameter choices. They are not a property of real engines.

## Presets

All presets use `bin_s = 60`, `duration_s = 6000` and 16 slots. Sessions have
16 turns, a 4000-token initial context, +2000 tokens per turn and 5 s mean
gaps. Prefill runs at 9000 tokens/s and decode takes 0.8 s per call. The
slowdown limit is 4.

| Preset | Changes from `trapped` | Why |
|---|---|---|
| `trapped` | Reference: base 0.5 sessions/s, x4 surge over [1800, 2400) s, `post_surge_factor = 1`, cache 1.8M tokens | At base rate the working set (about 0.8–1.3M tokens) fits, so the hit rate is about 0.89. The x4 surge also exceeds warm capacity (about 0.96 sessions/s), so a backlog builds, `W` passes `C` and LRU thrashes. Cold capacity (about 0.35/s) is below the base rate, so the backlog keeps growing after the surge. |
| `healthy` | Surge removed (`surge_start_s = surge_end_s = None`, both factors 1). Nothing else changed. | Same workload and cache with no surge: the system stays below the cliff. |
| `recovering` | Cache 36M tokens (20x) | The surge still builds a backlog that misses the slowdown limit for about the next 20 minutes. The peak working set (about 0.6 C) never passes the cache, so hits stay warm. The backlog then drains at the warm capacity and the run returns to baseline. |
| `overloaded` | Surge removed, base rate 1.25 sessions/s | A constant rate about 1.3x the warm-cache critical rate (16 / 16.6 s ≈ 0.96 sessions/s). The system cannot keep up even with a warm cache. |

Measured SEAM 5 statistics for seeds 0/1/2 (see `tests/test_sim_regimes.py` for the contract):

| Preset | Window statistics |
|---|---|
| healthy | TAIL sustain 1.005/0.985/0.983; TAIL hit 0.888; max W/C 0.72/0.73/0.73 |
| trapped | BASE sustain 0.997/1.002/0.985 and hit 0.888/0.887/0.888; TAIL sustain 0 and hit 0; mean TAIL W/C 23.6/22.6/24.4 |
| recovering | BASE as trapped; POST1 sustain 0.002/0.002/0.004 (hit stays 0.895); TAIL sustain 0.977/0.975/1.011 and hit 0.887/0.887/0.888 |
| overloaded | TAIL sustain 0 |

Each preset simulates in well under a second.
