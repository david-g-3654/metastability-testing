# Trap classifier

`trapdoor.classifier.classify(series, config=None)` takes a
`trapdoor.series.RunSeries` and returns a `Classification` with a `Label`
(`healthy`, `recovering`, `overloaded`, `trapped`), a one-sentence `reason`
naming the rule and the numbers, the per-window statistics, the pre-trigger hit
rate and the improvement figure. It is pure logic over the series and never
imports the simulator, so a real-engine harness can feed it through the same
seam.

The trapped rule follows section 7.1 of Lu et al., *When Cache Pressure Becomes a
Trap* (arXiv 2611.02543). The rules and thresholds marked "paper" below have been
checked against the text of section 7.1 (from a text extraction of the PDF, so
the paper's figures and tables were not part of that check). Rules marked "ours"
are choices this project made where the paper gives no definition.

```python
from trapdoor.classifier import Classification, ClassifierConfig, Label, WindowStats, classify
```

## Provenance of every rule and threshold

| Rule or threshold | Value | Source |
|---|---|---|
| Evaluation window length (`window_s`) | 1200 s | paper |
| Windows tiled backwards from run end; the final two decide | - | paper (final two windows); tiling ours |
| Degraded: median TTFT strictly above `ttft_degraded_s` | > 5 s | paper |
| Degraded: median first-call wait strictly above `first_call_wait_degraded_s` | > 300 s | paper |
| Degraded: never-started fraction at least `never_started_degraded_fraction` | >= 0.25 | paper |
| A window is degraded if any one criterion holds | - | paper |
| Recovering if both final windows degraded but improved by `improvement_min_fraction` | >= 0.25 | paper threshold |
| How "improved" is measured (`improvement_metrics`, relative drop, minimum over active metrics) | see below | ours |
| Trapped: absolute hit-rate drop from pre-trigger, in both final windows (`hit_rate_drop_min`) | >= 0.10 | paper |
| Trapped: second-to-last window ends this long after the trigger (`min_time_after_trigger_s`) | >= 2100 s | paper |
| Overloaded: both degraded, not improving, cache reuse retained | - | paper |
| Pre-trigger baseline window (`baseline_window_s`) | 1200 s before the trigger | ours |
| Healthy = neither final window degraded | - | ours |
| Recovering when only the second-to-last window is degraded | - | ours (consistent with the paper's "improving run") |
| Overloaded when only the final window is degraded | - | ours |
| Overloaded fallbacks: no trigger, windows end too early, hit rate undefined | - | ours |
| TTFT sample attributed to the bin of its first token | - | ours |
| First-call wait attributed to the bin where the first call starts service | - | ours |
| "Never started" = first call not started by run end or by removal, charged to the arrival bin | - | ours |
| Goodput and departures reported, not decision inputs | - | ours |

## Window statistics (`trapdoor/classifier/features.py`)

A window `[a, b)` uses only bins lying entirely inside it (`t[i] >= a` and
`t[i] + bin_s <= b`, with 1e-9 s slack for float noise).

| `WindowStats` field | Definition | `None` when |
|---|---|---|
| `median_ttft_s` | `statistics.median` of the concatenated per-bin TTFT samples | no samples |
| `median_first_call_wait_s` | same, over first-call wait samples | no samples |
| `never_started_fraction` | sum of `never_started_per_hour` / sum of `arrivals_per_hour` | zero arrivals |
| `hit_rate` | unweighted mean of the defined per-bin hit rates | no defined bin |
| `arrivals_per_hour`, `departures_per_hour`, `goodput_per_hour` | mean over the window's bins | never (0.0 for a window with no bins) |
| `degraded` | step 2 below | never |

An undefined statistic never satisfies a criterion. Nothing in the classifier
raises `ZeroDivisionError`, `TypeError` or `StatisticsError` on empty windows.

## Decision procedure

`END = series.duration_s`, `w = window_s`.

1. **Windows.** `[END-(k+1)w, END-kw)` for k = 0, 1, ... while the start is
   `>= 0`, returned chronologically; `W1 = windows[-2]`, `W2 = windows[-1]`. Any
   leftover at the start of the run is not used. Fewer than two windows, or a
   final window (W1 or W2) with no full bin, raises `ValueError('run too short ...')`.
2. **Degraded(W)**: median TTFT `> ttft_degraded_s`, or median first-call wait
   `> first_call_wait_degraded_s`, or never-started fraction
   `>= never_started_degraded_fraction`.
3. **Pre-trigger hit rate** `H0` = hit rate over
   `[max(0, surge_start_s - baseline_window_s), surge_start_s)`. `None` without a
   surge or without defined bins.
4. **Improvement**, computed only when W1 and W2 are both degraded. The active
   metrics are the members of `improvement_metrics` whose W1 value meets its
   degraded criterion. Each contributes `(v1 - v2) / v1`, or `0.0` if `v2` is
   undefined. Improvement is the minimum over the active metrics (every
   symptom must have improved), or `0.0` if none is active. It can be negative
   when things got worse. `Classification.improvement` is `None` otherwise.
5. **Labels.**

| W1 degraded | W2 degraded | Further condition | Label | Source |
|---|---|---|---|---|
| no | no | - | HEALTHY | ours |
| yes | no | - | RECOVERING | ours |
| no | yes | - | OVERLOADED | ours |
| yes | yes | improvement `>= improvement_min_fraction` | RECOVERING | paper |
| yes | yes | not improving; a trigger exists; `W1.end_s - surge_start_s >= min_time_after_trigger_s`; `H0`, `hit(W1)`, `hit(W2)` defined; `H0 - hit(W) >= hit_rate_drop_min` for both | TRAPPED | paper |
| yes | yes | not improving; drop below `hit_rate_drop_min` in either window | OVERLOADED (cache reuse retained) | paper |
| yes | yes | not improving; no trigger / windows end too early / a hit rate undefined | OVERLOADED (fallback) | ours |

The reason string names which case applied: `cache reuse retained` for the
paper's overloaded case, and `our fallback: no trigger`, `our fallback: windows
end too early` or `our fallback: hit rate undefined` for ours (checked in that
order).

Inclusive comparisons (`>=`) use 1e-9 slack so that, for example, a hit-rate
fall from 0.9 to 0.8 counts as a drop of at least 0.10 despite float rounding.
Strict comparisons (`>`) do not.

These are end-state semantics: a run that degraded and fully recovered before
the final two windows is HEALTHY.

## Paper details not yet modelled

Checking section 7.1 (and section 5) against the paper's text turned up four
details that the classifier and simulator do not yet follow. None changes a
label for the current presets, but each matters for later work:

- **Shed and rejected sessions count as failed**, and the paper's completion
  fraction covers all evaluated arrivals. Nothing here sheds or rejects yet; once
  a gateway does, a shed session must count against completion (and should
  count as never started), not drop out of the denominator.
- **Warm-start sessions are excluded from session metrics.** The paper admits a
  set of sessions at the start of each run and leaves them out. Our runs start
  empty, so there is nothing to exclude, and the first 20 to 30 minutes are a
  warm-up instead. A harness replaying real traces with a warm start must drop
  those sessions before building a `RunSeries`.
- **The improvement metric is unspecified.** The paper says only that the final
  windows "improve by less than 25%". Which metrics count, and how, is our choice
  (`improvement_metrics`, see above).
- **Labels are judged against a no-surge control with the same arrival schedule**
  (section 5). Our classifier instead compares a run with its own pre-trigger
  window (`H0` over `baseline_window_s`), so it can label a single run. The
  `healthy` preset is the matching no-surge control for `trapped` (same
  workload and schedule without the surge) and can be used for that comparison.
  The simulator now records goodput by arrival cohort, so the paper's goodput
  measure can be taken against that control (`cohort_goodput`, see
  [simulator.md](simulator.md)); the labels still use the single-run rules.

## Configuration

`ClassifierConfig` is a frozen dataclass; every threshold the classifier uses is
a field. Validation raises `ValueError` for: `window_s` or `baseline_window_s`
not positive; `ttft_degraded_s`, `first_call_wait_degraded_s` or
`min_time_after_trigger_s` negative; `never_started_degraded_fraction`,
`improvement_min_fraction` or `hit_rate_drop_min` outside `(0, 1]`;
`improvement_metrics` not a non-empty tuple of distinct names from
`median_ttft_s`, `median_first_call_wait_s`, `never_started_fraction`.

| Field | Default | Source |
|---|---|---|
| `window_s` | 1200.0 | paper |
| `ttft_degraded_s` | 5.0 | paper |
| `first_call_wait_degraded_s` | 300.0 | paper |
| `never_started_degraded_fraction` | 0.25 | paper |
| `improvement_min_fraction` | 0.25 | paper threshold, our operationalisation |
| `improvement_metrics` | `('median_ttft_s', 'median_first_call_wait_s', 'never_started_fraction')` | ours (the paper does not say which metric "improves") |
| `hit_rate_drop_min` | 0.10 | paper (absolute drop) |
| `min_time_after_trigger_s` | 2100.0 | paper |
| `baseline_window_s` | 1200.0 | ours |

## Example

```python
from trapdoor.classifier import ClassifierConfig, classify
from trapdoor.sim import scenario, simulate

result = classify(simulate(scenario('trapped', seed=0)), ClassifierConfig(hit_rate_drop_min=0.15))
print(result.label.value, '-', result.reason)
print(result.pre_trigger_hit_rate, result.windows[-1].hit_rate, result.improvement)
```
