# Trapdoor

Agent-serving systems that share a prefix cache can be knocked by a short
surge into a metastable "trapped" state: cache hit rate falls and latency stays
degraded long after load returns to a level they previously handled, while
sessions keep completing at a reduced rate. Trapdoor is a toolkit for testing
for that failure. See `TRAPDOOR.md` for the full blueprint.

## What this slice contains

- **Simulator** (`trapdoor/sim/`): a deterministic, standard-library discrete-event
  simulator of agent sessions sharing a prefix cache, with surge injection,
  four preset scenarios (`healthy`, `recovering`, `overloaded`, `trapped`) and
  three interventions on the trapped preset (`kill_surge_sessions`,
  `post_surge_low`, `post_surge_high`). Model, assumptions and measured
  behaviour: [docs/simulator.md](docs/simulator.md).
- **Trap classifier** (`trapdoor/classifier/`): labels a run healthy,
  recovering, overloaded or trapped using the trapped-state rule from section 7.1
  of Lu et al. (arXiv 2611.02543): degraded final windows (median TTFT,
  first-call wait, never-started fraction), no improvement, and a hit-rate drop
  from before the trigger. Every rule is marked as taken from the paper or ours
  in [docs/classifier.md](docs/classifier.md).
- **Seed sweep** (`trapdoor/sweep.py`): label counts and the probability of
  being trapped, with a 95% Wilson interval, per preset over many seeds. The
  recorded 50-seed run is in [docs/sweep.md](docs/sweep.md).
- **Surge-by-load map** (`trapdoor/surge_map.py`): the post-surge arrival
  experiment of section 5.2 of the paper, over surge sizes from +25 % to
  +300 %, each run judged against a no-surge control. Protocol, recorded run and
  comparison with the paper: [docs/surge_map.md](docs/surge_map.md).
- **Real-engine harness** (`trapdoor/harness/`): writes the surge protocol as an
  inference-perf run against vLLM or SGLang, and turns the run's reports into
  the same `RunSeries` the classifier reads. It needs a patch to inference-perf
  (time-varying, Poisson session arrivals) that is not upstream yet, and it has
  run only against a local mock server. How it works and the GPU plan:
  [docs/harness.md](docs/harness.md).
- The simulator, the harness and the classifier are joined only by
  `trapdoor/series.py` (`RunSeries`, `Label`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/surge_map_dark.svg">
  <img alt="Heatmap of seeds trapped by a ten-minute surge in the simulator, by surge size and post-surge arrival rate. Surges up to +100 % never trap; a +300 % surge traps from 0.2 lambda_ref up; at 0.9 the no-surge controls fail too." src="docs/img/surge_map_light.svg">
</picture>

Where a ten-minute surge traps the simulated deployment (seeds of 3, against a
no-surge control). Uncalibrated simulator, not a measurement; see
[docs/surge_map.md](docs/surge_map.md).

Not in this slice: a run on a real GPU, replay of recorded agent traces, the
detector/exporter, the Go gateway, and Grafana dashboards.

## Quickstart

```
python3 -m trapdoor run --scenario trapped
python3 -m trapdoor run --scenario healthy
python3 -m trapdoor run --scenario recovering --seed 1 --json
python3 -m trapdoor sweep --seeds 10 --scenario trapped --scenario healthy
python3 -m trapdoor sweep            # all presets, seeds 0..49
python3 -m trapdoor cohort           # trapped goodput against a no-surge control
python3 -m trapdoor surge-map        # where a surge traps, by surge size and post-surge rate
python3 -m trapdoor harness-plan ... # inference-perf config for one real-engine run (docs/harness.md)
python3 -m trapdoor harness-classify REPORTS --plan DIR ...  # classify that run
```

`run` prints the label, the reason, the statistics of the final two windows,
the pre-trigger hit rate, the improvement figure and the tail departure rate
(also as a fraction of the reference overload rate when the run knows it).

`cohort` takes the paper's goodput measure (section 3.2): the sessions arriving
in the hour after the surge, run and no-surge control both 14 400 s long
(`--duration`) so the cohort can finish. It prints arrivals, completions and
good sessions for each, and the run's goodput as a fraction of the control's.
For `trapped` that fraction is 0, a known gap (see
[docs/simulator.md](docs/simulator.md)). It warns when the control's cohort
has not finished by run end.

From Python:

```python
from trapdoor.sim import intervention, scenario, simulate
from trapdoor.classifier import classify

result = classify(simulate(scenario('trapped', seed=0)))
print(result.label.value, '-', result.reason)

killed = classify(simulate(intervention('kill_surge_sessions', seed=0)))
print(killed.label.value)
```

## Tests

```
python3 -m pytest -q            # full suite, about 15 s
python3 scripts/measure_lref.py # the λref capacity and run-length measurements, about 30 s
```

`pytest.ini` disables an unrelated third-party pytest plugin (`dash`) that fails
to load on some machines; `-p no:dash` is harmless where it is not installed.

CI (`.github/workflows/tests.yml`) runs the suite on Python 3.9 and 3.12, and
the measurement script with `--quick`, on every push to `master` and every pull
request.

## Requirements

Python 3.9 or newer. No third-party runtime dependencies: the simulator runs on
a small standard-library event loop. pytest is needed only to run the tests.

## Caveats

- The simulator is uncalibrated and qualitative. It shows the shape of the
  failure, not numbers for any real engine or GPU. Do not quote its output as
  a measurement; see [docs/simulator.md](docs/simulator.md) for its assumptions
  (including ones the paper does not make) and known limitations.
- The classifier's paper rules match the text of section 7.1 of arXiv
  2611.02543. Several rules (healthy, the improvement measure, the baseline
  window, sample attribution, never-started, the overloaded fallbacks) are our
  own choices, and a few paper details are not modelled yet (see
  [docs/classifier.md](docs/classifier.md)).
- Labels describe the end state: a run that degraded and fully recovered
  before the final two windows is labelled healthy.
- The papers the blueprint relies on are preprints.

## When not to use this

- To size or capacity-plan a real deployment: nothing here is calibrated.
- As a production alert: the classifier works on whole runs after the fact.
- For workloads without shared, reusable prefixes, where the trap mechanism
  does not apply.

## Licence

Apache License 2.0; see [LICENSE](LICENSE).
