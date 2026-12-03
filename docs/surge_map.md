# Surge-by-load map

`python3 -m trapdoor surge-map` runs the post-surge arrival experiment of
section 5.2 of Lu et al. (arXiv 2611.02543) in the simulator, over a range of
surge sizes, and maps where a ten-minute surge traps the deployment.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/surge_map_dark.svg">
  <img alt="Heatmap of seeds trapped by a ten-minute surge, by surge size (+25 % to +300 %) and post-surge arrival rate (0.1 to 0.9 lambda_ref). Surges up to +100 % never trap. A +300 % surge traps 2 of 3 seeds at 0.2 and every seed from 0.3 to 0.8. A +200 % surge traps 2 of 3 seeds at 0.7 and 0.8. At 0.9 every no-surge control is itself trapped." src="img/surge_map_light.svg">
</picture>

## Protocol

Taken from section 5.2 of the paper:

- Each run starts at 0.5 λref and receives a ten-minute surge in minutes 15 to 25.
- Arrivals are then set to a post-surge rate between 0.1 and 0.9 λref.
- Within a seed, every run has the same history up to minute 25 (the same seed
  drives the same arrivals; the schedules differ only from the surge on).
- The §7.1 trapped-state rule is applied to the final two 20-minute windows of a
  two-hour run, against a **no-surge control with the same arrival schedule**.
- Three seeds per cell.

Our additions and choices:

- **Surge sizes.** Section 5.2 reports +100 % and +300 %. The map also runs
  +25 %, +50 % and +200 %, so it spans the +25 % to +300 % range of section 4.1.
- **Warm-up.** The paper's simulator replays a warm start; ours starts empty.
  Each run therefore begins with a 30-minute warm-up at 0.5 λref, and the
  paper's two-hour timeline follows it unchanged (surge at 2700 to 3300 s, end at
  9000 s). At minute 15 of a cold start the population is still about 15 %
  below its steady level.
- **How the control is used.** The paper says only that runs are compared
  against no-surge controls. Here a seed counts as *trapped by the surge* when its
  run is labelled `trapped` and the control with the same seed and post-surge
  rate is labelled `healthy`. Where a control is not healthy, the map hatches
  the cell instead of counting it.
- Config: `trapdoor.sim.surge_by_load(seed, surge_size, post_fraction, control)`.
  Logic: `trapdoor/surge_map.py` (pure over an injectable runner).

```
python3 -m trapdoor surge-map                      # the map below, about 35 s
python3 -m trapdoor surge-map --seeds 10 --surge 3 --post 0.2 --post 0.3
python3 -m trapdoor surge-map --json > results/surge_map_3seeds.json
python3 scripts/plot_surge_map.py results/surge_map_3seeds.json docs/img/surge_map
```

Like `sweep`, `surge-map` exits 0 whenever every run completed, whatever the
labels.

## Recorded run

- Command: `python3 -m trapdoor surge-map --json > results/surge_map_3seeds.json`
- Date: 2026-12-03 (05:31 UTC), Python 3.9.6, macOS laptop, default `ClassifierConfig`
- Run time: 33.6 s for 135 runs and 27 controls
- Raw output: [results/surge_map_3seeds.json](../results/surge_map_3seeds.json)

```
Seeds (of 3) trapped by the surge: run trapped, no-surge control healthy.
"*" marks a rate where some control is not healthy, so a trap there is not
the surge alone.

surge         0.1    0.2    0.3    0.4    0.5    0.6    0.7    0.8    0.9   <- post-surge rate / lambda_ref
+25%          0/3    0/3    0/3    0/3    0/3    0/3    0/3    0/3   0/3*
+50%          0/3    0/3    0/3    0/3    0/3    0/3    0/3    0/3   0/3*
+100%         0/3    0/3    0/3    0/3    0/3    0/3    0/3    0/3   0/3*
+200%         0/3    0/3    0/3    0/3    0/3    0/3    2/3    2/3   0/3*
+300%         0/3    2/3    3/3    3/3    3/3    3/3    3/3    3/3   0/3*

control         0      0      0      0      0      0      0      0      3   <- controls not healthy
```

Mean live sessions at run end, +300 % surge against its control: 31 / 17 at
0.1 λref, 196 / 36 at 0.2, 428 / 65 at 0.3, 681 / 116 at 0.5, 1053 / 169 at 0.8.
In trapped cells the population is still growing when the run ends.

## Against the paper

| | Paper (section 5.2, H200 1P3D) | This simulator |
|---|---|---|
| +100 % surge | Healthy at every tested rate | Never trapped (0.1 to 0.8 λref) |
| +300 % surge, lowest rate that traps | 0.2 λref on GPU-only caching (every seed recovers at 0.1); with a host tier, 0.3 (2 of 3 seeds at 0.3 and 0.4, every seed from 0.5) | 0.2 λref, 2 of 3 seeds (every seed escapes at 0.1); every seed from 0.3 |
| No-surge control at 0.9 λref | Not reported as failing | Trapped on every seed |

The +100 % and +300 % rows follow the paper's GPU-only deployment closely. The
simulator is uncalibrated, so this is agreement in shape, not in numbers.

**The 0.9 λref column is not a surge effect.** In this model the cache is
sized just above the healthy working set at 0.5 λref. At a steady 0.9 λref the
warm working set reaches about 2.1 times the cache, which is the paper's cliff
(about twice capacity), and the hit rate falls to about 0.35 with no surge at
all; at 0.8 λref it stays at about 1.4 times the cache and healthy. So the
model's cache, not its compute, limits sustained load just below 0.9 λref, and
λref (a warm-cache capacity) overstates what this deployment can sustain.

**Not yet tried.** Section 4.1's own figure varies base load rather than the
post-surge rate; that map, more seeds per cell, and a host-tier cache are open.
