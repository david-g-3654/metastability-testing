# Trap classifier

> **Provisional.** Every threshold below, and the regime definitions themselves
> (what counts as healthy, recovering, overloaded or trapped), are provisional.
> The BASIN paper's exact trapped-state thresholds are unverified (see
> TRAPDOOR.md, "Unverified items to confirm"). The only numbers used as anchors
> are the blueprint's reported prefix hit-rate fall from 0.95 to 0.27 and the
> roughly 88% goodput loss after a surge. Treat the defaults as starting points
> for experiments, not as validated cut-offs.

`trapdoor.classifier.classify(series, config=None)` takes a
`trapdoor.series.RunSeries` and returns a `Classification` with a `Label`
(`healthy`, `recovering`, `overloaded`, `trapped`), a one-sentence `reason`
naming the rule and the numbers, and the statistics it used. It is pure logic
over the series: it never imports the simulator, so a real-engine harness can
feed it later through the same seam.

## Window statistics

For a window `[a, b)` the classifier uses only bins lying entirely inside it:
`bins(a, b)` are the indices `i` with `t[i] >= a` and `t[i] + bin_s <= b`.

| Statistic | Definition | Undefined when |
|---|---|---|
| `sustain(a, b)` | sum of `goodput_per_hour` / sum of `arrivals_per_hour` over the bins | no bins, or zero arrivals |
| `hit(a, b)` | unweighted mean of the non-`None` `hit_rate` values over the bins | no bins, or every hit rate is `None` |
| `offered(a, b)` | mean of `offered_per_hour` over the bins | no bins |

Undefined statistics are returned as `None` (see `trapdoor/classifier/features.py`);
they never raise.

Windows, with `END = duration_s`:

- `TAIL = [END - window_s, END)`
- `BASE = [warmup_s, surge_start_s)` (surge runs only)
- rolling post-surge windows `w_j = [u_j, u_j + window_s)` for every bin start
  `u_j >= surge_end_s` whose window fits before `END`. If `window_s` is not a
  multiple of `bin_s`, the tail itself is appended as the last window, so the last
  rolling window is always the tail.

`working_set_tokens` is reported by the simulator but is not a decision input.

## Decision procedure

1. **Run too short** (`ValueError`): the tail window has no bins; or, with a
   surge, `BASE` has no bins, or `surge_end_s + window_s > END`.
2. **No surge.** `healthy` if `sustain(TAIL) >= baseline_sustain_min` and
   `hit(TAIL) >= baseline_hit_rate_min`; otherwise `overloaded`. A run without a
   demonstrated-healthy baseline is never called trapped.
3. **Surge, baseline.** `S0 = sustain(BASE)`, `H0 = hit(BASE)`. If either is
   undefined, `ValueError`. If `S0 < baseline_sustain_min` or
   `H0 < baseline_hit_rate_min`: `overloaded`.
4. **Rolling windows.** `ok_j` holds when
   `sustain(w_j) >= goodput_recovered_fraction * S0` and
   `hit(w_j) >= hit_rate_recovered_fraction * H0`.
5. **Tail recovered** (last window ok). `j*` is the earliest `j` such that every
   window from `j` to the end is ok; `time_to_recover_s = u_j* - surge_end_s`.
   `healthy` if `time_to_recover_s <= healthy_grace_s`, else `recovering`.
6. **Tail not recovered.**
   - `overloaded` if `offered(TAIL) > offered(BASE) * (1 + load_tolerance)`: the
     load never came back down, so a slow tail says nothing about a trap.
   - otherwise `trapped` if `sustain(TAIL) < goodput_trapped_fraction * S0` and
     `hit(TAIL) < hit_rate_trapped_fraction * H0`: load is back at a level the
     system served well before the surge, yet both goodput and cache hit rate stay
     collapsed.
   - otherwise `recovering` with `time_to_recover_s = None` (degraded, but not
     deep enough to call trapped).

### Corner cases

- An undefined window statistic is never "ok" and never satisfies a trapped
  condition. A no-surge run whose tail has zero arrivals is therefore
  `overloaded`; a surge run whose tail has no defined hit rate cannot be
  `trapped` and ends up `recovering` (with `time_to_recover_s = None`) unless
  the load rule fires.
- A recovery that relapses counts from the start of the final unbroken run of
  ok windows, not the first ok window.
- Windows aggregate over bins, so a window can be ok while still containing a
  few bad bins; `time_to_recover_s` therefore measures when windowed service
  returned, not the first good bin.
- With the default `healthy_grace_s = 0`, a surge run is `healthy` only if the
  very first post-surge window is already ok (when `surge_end_s` is a bin start).
- `S0 > 0` is guaranteed before any fraction is applied, because
  `baseline_sustain_min > 0`.

## Configuration

`ClassifierConfig` is a frozen dataclass; every threshold the classifier uses
is a field. Validation (`ValueError`): `window_s > 0`; `warmup_s >= 0`; all
fractions and minimums in `(0, 1]`; each trapped fraction no larger than the
matching recovered fraction; `load_tolerance >= 0`; `healthy_grace_s >= 0`.

| Field | Default | Meaning (all provisional) |
|---|---|---|
| `warmup_s` | 600.0 | Seconds at run start excluded from the baseline window while the cache warms. |
| `window_s` | 900.0 | Length of the tail window and of each rolling post-surge window. |
| `baseline_sustain_min` | 0.8 | Minimum goodput/arrivals for a window to count as healthy (no-surge tail, surge baseline). |
| `baseline_hit_rate_min` | 0.5 | Minimum prefix hit rate for a window to count as healthy. |
| `goodput_recovered_fraction` | 0.8 | A post-surge window is ok when its sustain is at least this fraction of `S0`... |
| `hit_rate_recovered_fraction` | 0.8 | ...and its hit rate is at least this fraction of `H0`. |
| `goodput_trapped_fraction` | 0.5 | Trapped requires tail sustain below this fraction of `S0`... |
| `hit_rate_trapped_fraction` | 0.6 | ...and tail hit rate below this fraction of `H0`. |
| `load_tolerance` | 0.1 | Tail offered load more than this fraction above baseline means overload, not a trap. |
| `healthy_grace_s` | 0.0 | A surge run that recovers within this many seconds of surge end is labelled healthy. |

For scale: the blueprint's reported collapse (hit rate 0.95 to 0.27 is about
0.28 of baseline; about 88% goodput loss is about 0.12 of baseline) sits well
inside the default trapped fractions of 0.6 and 0.5. The defaults are
deliberately loose; nothing beyond those two reported numbers calibrates them.

## Example

```python
from trapdoor.classifier import ClassifierConfig, classify
from trapdoor.sim import scenario, simulate

result = classify(simulate(scenario('trapped', seed=0)), ClassifierConfig(load_tolerance=0.05))
print(result.label.value, '-', result.reason)
```
