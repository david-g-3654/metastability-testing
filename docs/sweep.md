# Seed sweep

`python3 -m trapdoor sweep` runs each preset scenario for seeds `0..N-1`,
classifies every run with the default `ClassifierConfig`, and reports per
preset the label counts and the probability of being trapped with a 95% Wilson
score interval.

```
python3 -m trapdoor sweep [--seeds N] [--scenario NAME ...] [--json]
```

- `--seeds N`: number of seeds, run as `0..N-1` (default 50; must be at least 1).
- `--scenario NAME`: repeatable; default is all four presets
  (`healthy`, `recovering`, `overloaded`, `trapped`) in that order.
- `--json`: one JSON object, `{"seeds": N, "scenarios": {name: {"n", "counts",
  "trapped", "p_trapped", "wilson95": [lo, hi]}}}`.
- Exit status 0 when every run completed, whatever the labels; 2 on an unknown scenario, a bad `--seeds`, or a run
  the classifier rejects. There is deliberately no `--fail-on` flag.

The logic lives in `trapdoor/sweep.py` (`run_sweep(seeds, scenarios, runner,
config=None)`) as a pure function over an injectable `runner(name, seed) ->
RunSeries`; the default runner imports the simulator only when called.

Wilson interval for `k` trapped out of `n` runs, `z = 1.95996`:
`centre = (p + z^2/2n) / (1 + z^2/n)`,
`half = z * sqrt(p(1-p)/n + z^2/4n^2) / (1 + z^2/n)`, clamped to `[0, 1]`, with
the bound set exactly to 0 at `k = 0` and to 1 at `k = n`. With 50 seeds and no
trapped runs the upper bound is about 0.071.

The simulator is uncalibrated (see [simulator.md](simulator.md)); these numbers
describe the model's presets, not any real system.

## Recorded 50-seed run

- Command: `python3 -m trapdoor sweep --seeds 50`
- Date: 2026-12-03 (04:37 UTC), Python 3.9.6, macOS laptop, default `ClassifierConfig`;
  re-run after λref stopped rounding the decoder count (761.6/h to 817.2/h, so
  every preset's rates rose by about 7 %)
- Run time: 49.4 s wall clock for all 200 runs
- Exit status: 0. This says only that every run completed and was classified.
  The sweep exits 0 whatever the labels are (there is no `--fail-on`), so read
  the table, not the exit status: seed 21 below is mislabelled and the run still
  exits 0.

```
seeds 0..49
scenario                   n     healthy  recovering  overloaded     trapped    P(trap)  95% Wilson
healthy                   50          50           0           0           0      0.000  [0.000, 0.071]
recovering                50           0          49           1           0      0.000  [0.000, 0.071]
overloaded                50           0           0          50           0      0.000  [0.000, 0.071]
trapped                   50           0           0           0          50      1.000  [0.929, 1.000]
```

Every preset got its intended label on 49 or 50 of 50 seeds. The exception is
`recovering` seed 21, labelled `overloaded`: it is still draining at run end,
and its final windows improved by 0.224, just under the 0.25 bar. Before the
λref fix all 50 were `recovering`; the higher base rate slows the drain. We
left the preset as it is rather than tune it back. This shows that the presets
are robust to the seed within this model. It does not show that a real system
behaves the same way.
