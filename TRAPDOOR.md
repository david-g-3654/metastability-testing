# Trapdoor

**Metastability testing and trap-aware admission for agent serving.**

> Status: project brief, pre-implementation. "Trapdoor" is a working name.
> Last updated: 2026-12-03

---

## 1. One-paragraph pitch

Agent sessions are closed loops whose context grows every turn, so efficient serving depends on prefix (KV) caching. Recent work shows that a short traffic surge can push an agent-serving cluster into a *trapped* state: the cache thrashes, goodput collapses, and the system stays collapsed long after traffic returns to a level it previously handled. Trapdoor is three things in one repo:

1. **A chaos harness** that replays agent traces against vLLM, SGLang or llm-d, injects controlled surges, and classifies each run as healthy, recovering, overloaded or trapped.
2. **An early-warning detector** that estimates the live working set against the cache cliff, using only metrics the engines already export.
3. **An engine-agnostic gateway** that applies working-set admission, parking of already-admitted sessions, and shedding, to prevent traps and get out of them.

---

## 2. The problem and the evidence

| Finding | Source |
|---|---|
| On SGLang, a ten-minute surge cut goodput by about 88% over the following hour. Removing the leftover burst sessions restored service within minutes. | Lu, Zhou, Lin, Ustiugov, *When Cache Pressure Becomes a Trap* (arXiv 2611.02543) |
| Prefix hit rate fell from 0.95 to 0.27 and median TTFT reached about 60 s, even after arrivals returned to a previously sustainable rate. | arXiv 2611.02543 |
| Utilisation, queue length and KV usage showed headroom and gave little warning. Hit rate collapses once the working set reaches roughly twice cache capacity. | arXiv 2611.02543 |
| The authors' fluid model flagged all 17 cache-first deployments out of 36 simulated. Their controller, BASIN, reports 1.20–1.70x Continuum's goodput and 2.35–3.59x HiCache's on H200s. | arXiv 2611.02543 |
| The regime reproduces on vLLM and SGLang. A KV-demand budgeter prevented the failure in every tested run, and parking admitted sessions recovered runs that admission throttling alone did not. | Huang and Liu, *Bursts That Outlast Themselves* (arXiv 2611.13412) |

All of the above are 2026 preprints, not peer reviewed, and the numbers come from the authors' own setups.

---

## 3. The gap

| Existing work | What it does | What it lacks |
|---|---|---|
| kubernetes-sigs/inference-perf (v0.7.x) | Replays agentic session traces with tool gaps | Measures capacity, not surge-and-recover hysteresis. No trap classification. |
| AgentPerfBench (arXiv 2609.34683) | Workload and telemetry framework | No metastability protocol, no controller |
| ARIES (arXiv 2607.29069, open source) | Workload and telemetry framework | No metastability protocol, no controller |
| llm-d router issue #2964 | Ports ThunderAgent session-level admission into the llm-d router | WIP/alpha. Its own cost note says some sessions wait minutes before admission. |
| BASIN controller | Working-set admission | No code release found (unconfirmed) |
| KV-demand budgeter (2611.13412) | Budgeting plus parking | No code release found (unconfirmed) |

**Before starting, spend a day re-checking** the llm-d issue tracker, inference-perf releases, and arXiv for a BASIN or budgeter code drop. This area moves quickly.

---

## 4. What is new here

1. **A reusable, pre-registered metastability conformance test.** A sweep over surge factor, base load and post-surge arrival rate, using the BASIN paper's trapped-state definition. Runs against any OpenAI-compatible endpoint and ships as an inference-perf plugin.
2. **An online vulnerability estimator** built only from exported metrics: working set `W = N * c_mean` (live sessions times mean context) against the profiled cache cliff.
3. **A combined gateway.** BASIN-style working-set admission plus 2611.13412-style parking and shedding, implemented as an Envoy `ext_proc` service or an llm-d EPP plugin, so it is engine-agnostic.
4. **A calibrated discrete-event simulator**, so people without data-centre GPUs can explore their own vulnerability region.

Non-goals for v0: multi-tenant fairness, cost-optimal autoscaling, and modifying engine internals.

---

## 5. Architecture

```mermaid
flowchart LR
    T[Agent traces] --> H[Chaos harness]
    H -->|sessions + surges| G[Trapdoor gateway]
    G -->|admit / park / shed| E[vLLM / SGLang / llm-d]
    E -->|Prometheus metrics| D[Detector]
    D -->|working set vs cliff| G
    E -->|per-request timings| C[Trap classifier]
    H --> C
    C --> R[Report: healthy / recovering / overloaded / trapped]
    S[Simulator] -.calibrated against.-> R
```

| Component | Stack | Notes |
|---|---|---|
| Harness | Python, built on inference-perf | Replays TraceLab, Exgentic or Terminal-Bench traces; injects surges |
| Trap classifier | Python | Labels each run from windowed TTFT, first-call wait, never-started fraction and hit-rate time series (section 7.1 rule) |
| Detector | Go or Python Prometheus exporter, Grafana dashboard | Publishes `W`, cliff estimate, and margin |
| Gateway | Go; Envoy `ext_proc` or llm-d EPP plugin | Requires a session-ID header; policies are pluggable |
| Simulator | Python, standard library only (heapq event loop) | Must be calibrated against measured runs, not assumed |

### Gateway policy sketch

- **Admit** a new session only if projected working set stays under a safety fraction of the profiled cliff.
- **Park** already-admitted sessions (hold their next call) when the margin goes negative, lowest-progress first.
- **Shed** parked sessions past a wait deadline, with an explicit error the client can retry on.
- Every decision is logged with the inputs that produced it.

---

## 6. MVP scope (about 8–10 weeks, one engineer)

| Weeks | Deliverable |
|---|---|
| 1 | Re-check the gap. Write the design doc and pre-register the benchmark configs. |
| 2–3 | Surge harness on inference-perf; trace replay against one engine. |
| 3–4 | Trap classifier; reproduce the trapped regime on a single GPU. |
| 4–5 | Simulator that reproduces the papers' qualitative regimes; calibrate against week 3–4 runs. |
| 6–7 | Detector exporter and dashboard. |
| 7–9 | Gateway with working-set admission plus parking for a single vLLM or SGLang instance. |
| 9–10 | Full evaluation sweep, write-up, `make reproduce`. |

### Stretch goals

- Prefill/decode-disaggregated deployments
- Multi-replica routing
- A peak-context predictor
- Upstream contribution to llm-d
- A public metastability scorecard across engine versions

---

## 7. Evaluation plan

**Protocol.** Replay coding-agent traces at 0.5x the profiled critical rate, with x2–x6 surges lasting 10–20 minutes. Three or more seeds per cell, with confidence intervals.

**Metrics**

- Goodput: sessions per hour with slowdown <= 4 and at least 95% of the session's decode steps meeting a 50 ms inter-token-latency SLO (the BASIN paper's definition)
- Probability of becoming trapped
- Time to recover
- p90 first-call wait
- Percentage of sessions shed

**Baselines**

- Engine default
- ThunderAgent plugin
- Continuum-style TTL pinning
- No control

**Simulator fidelity.** Report simulator-versus-measured error for every baseline. The BASIN simulator overestimated some baselines by 33–37%, so fidelity has to be shown.

---

## 8. Compute and cost

- Harness and simulator development: laptop.
- Real validation: at least one data-centre GPU, ideally a small prefill/decode pair.
- A small model on a single 24–80 GB GPU should show the qualitative effect. This is an estimate, not a measured result, and is the first thing to confirm.
- Budget: roughly hundreds to low thousands of US dollars in rented GPU time.

---

## 9. Risks

| Risk | Mitigation |
|---|---|
| llm-d, NVIDIA Dynamo, SGLang or the BASIN authors ship the controller first | Lead with the harness and detector, which nobody has shipped. Treat an upstream merge as success. |
| GPU cost | Do as much as possible in the simulator; keep the measured sweep small and pre-registered. |
| Simulator fidelity is poor | Publish the calibration error; don't claim results the simulator alone produced. |
| The effect doesn't reproduce on small hardware | Find out in weeks 3–4, before building the gateway. |
| Source results don't generalise | State the hardware, engine version and trace for every number. |

---

## 10. Repo layout (proposed)

```
trapdoor/
  README.md
  docs/
    design.md            # RFC: alternatives considered, failure model, non-goals
    prereg/              # benchmark configs committed before runs
  harness/               # inference-perf plugin, surge injection
  classifier/
  detector/              # Prometheus exporter, Grafana dashboard JSON
  gateway/               # Go, ext_proc / EPP plugin
  sim/                   # discrete-event model + calibration
  results/               # raw results, or pointers to an archive
  Makefile               # make reproduce
```

---

## 11. Presentation checklist

- [ ] README opens with the problem in one sentence and a headline result with baseline and confidence interval
- [ ] 60-second quickstart using the simulator, no GPU needed
- [ ] "When not to use this" section
- [ ] Design doc with rejected alternatives
- [ ] Pinned dependencies, fixed seeds, `make reproduce` regenerates every table and figure
- [ ] CI runs a small simulator benchmark on every PR
- [ ] Semantic versioning and a changelog
- [ ] One long-form blog post: "Your agent cluster can fall into a trap at half its rated load"
- [ ] Upstream issue or PR to inference-perf and llm-d

---

## 12. References

- Lu, Zhou, Lin, Ustiugov. *When Cache Pressure Becomes a Trap: Metastability in Agent Serving.* arXiv 2611.02543. https://arxiv.org/abs/2611.02543
- Huang, Liu. *Bursts That Outlast Themselves.* arXiv 2611.13412. https://arxiv.org/abs/2611.13412
- AgentPerfBench. arXiv 2609.34683. https://arxiv.org/abs/2609.34683
- ARIES. arXiv 2607.29069. https://arxiv.org/abs/2607.29069 — code: https://github.com/hyscale-lab/ARIES
- Pre-registration example. arXiv 2611.08902. https://arxiv.org/abs/2611.08902
- kubernetes-sigs/inference-perf. https://github.com/kubernetes-sigs/inference-perf
- llm-d router issue #2964. https://github.com/llm-d/llm-d-router/issues/2964

### Unverified items to confirm

- Whether BASIN or the 2611.13412 budgeter has released code
- Whether the trapped regime reproduces on a single 24–80 GB GPU

### Confirmed

- Trapped-state thresholds: the classifier's rules match the text of section 7.1 of the BASIN paper (arXiv 2611.02543), checked against a text extraction of the PDF (figures and tables not covered). The paper gives no formal rule for "healthy" and does not say which metric "improves"; those remain our choices (see docs/classifier.md).
