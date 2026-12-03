# Trapdoor

Agent-serving systems that share a prefix cache can be knocked by a short
surge into a metastable "trapped" state, where cache hit rate and goodput stay
collapsed even after load returns to a level they previously handled.
Trapdoor is a toolkit for testing for that failure. See `TRAPDOOR.md` for the full
blueprint.

## What this v0 slice contains

- **Simulator** (`trapdoor/sim/`): a deterministic, standard-library discrete-event
  simulator of agent sessions sharing a prefix cache, with optional surge
  injection and four preset scenarios (`healthy`, `recovering`, `overloaded`,
  `trapped`). See [docs/simulator.md](docs/simulator.md).
- **Trap classifier** (`trapdoor/classifier/`): labels a run as healthy,
  recovering, overloaded or trapped from binned goodput, arrivals and hit rate.
  See [docs/classifier.md](docs/classifier.md).
- The two are joined only by `trapdoor/series.py` (`RunSeries`, `Label`), so a
  real-engine harness can feed the classifier later.

Not in this slice: the detector/exporter, the Go gateway, replay of real-engine
traces, and Grafana dashboards.

## Quickstart

```
python3 -m trapdoor run --scenario trapped
python3 -m trapdoor run --scenario healthy
python3 -m trapdoor run --scenario recovering --seed 1 --json
```

From Python:

```python
from trapdoor.sim import scenario, simulate
from trapdoor.classifier import classify

series = simulate(scenario('trapped', seed=0))
result = classify(series)
print(result.label.value, '-', result.reason)
```

## Tests

```
python3 -m pytest -q
```

`pytest.ini` disables an unrelated third-party pytest plugin (`dash`) that fails
to load on some machines; drop the `addopts` line if you do not have it.

## Requirements

Python 3.9 or newer. No third-party runtime dependencies: the blueprint's SimPy
simulator is replaced by a small standard-library event loop. pytest is needed
only to run the tests.

## Caveats

- The simulator is uncalibrated and qualitative. It shows the shape of the
  failure (a surge pushing the working set past cache capacity, then a
  self-sustaining collapse), not numbers for any real engine or GPU.
- Classifier thresholds and the regime definitions are provisional: the BASIN
  paper's trapped-state thresholds are unverified.
- The papers the blueprint relies on are preprints.

## When not to use this

- To size or capacity-plan a real deployment: nothing here is calibrated.
- As a production alert: the classifier works on whole runs after the fact
  and its thresholds are guesses.
- For workloads without shared, reusable prefixes, where the trap mechanism
  does not apply.
