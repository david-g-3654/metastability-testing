# Real-engine harness

Step 4 of the plan: run the surge protocol of the simulated map (paper
section 5.2) against a real engine, and classify the run with the same
classifier. Nothing here has run on a GPU yet. It has run end to end against a
local mock server only, so no number below is a measurement of a real engine.

```
python3 -m trapdoor harness-plan --out runs/s300-p03 --lref 0.2 --surge 3 --post 0.3 \
    --token-scale 0.1 --base-url http://127.0.0.1:8000 \
    --model Qwen/Qwen2.5-7B-Instruct --tokenizer Qwen/Qwen2.5-7B-Instruct --max-model-len 32768
inference-perf --config_file runs/s300-p03/inference-perf.yaml
python3 -m trapdoor harness-classify runs/s300-p03/reports --plan runs/s300-p03 \
    --cache-capacity-tokens 1200000 --unloaded-call-s 0.35
```

The numbers in that example are placeholders: `--lref`,
`--cache-capacity-tokens` and `--unloaded-call-s` are measured on the engine
(see [GPU plan](#gpu-plan)).

## What it needs from inference-perf

inference-perf v0.7.1 cannot run the protocol. A stage boundary tears down the
sessions still running, so a surge written as its own stage kills the surge's
sessions at its end, which is the kill intervention rather than the experiment.
Session starts are evenly spaced, not Poisson. So the harness needs a patch to
inference-perf, on the local branch `session-arrival-schedule` (from upstream
`main` at e3233b5), not yet offered upstream:

- `session_rate` takes a deterministic expression over stage time `t`, such as
  `Piecewise((0.1, t < 2700), (0.4, t < 3300), (0.06, True))`, so the whole
  protocol is one stage and the surge's sessions run on after it.
- `session_arrivals: poisson` starts sessions as a Poisson process with that
  intensity (time-rescaling of the integrated rate), seeded from
  `load.base_seed`.
- A session the stage could not start on time starts as soon as it can, so a
  slow loop never thins the schedule.
- Session reports carry `stage_metadata.start_perf_counter`, the stage start
  on the clock of the per-request timestamps, so a request can be placed on `t`.

Until it is merged, install inference-perf from that branch.

## The run

`harness-plan` writes `protocol.json` (the schedule, rescaled from the
simulator's lambda_ref to the engine's) and `inference-perf.yaml` (JSON, which
YAML reads). The run is one open-loop stage (`concurrent_sessions: 0`) of
`synthetic_agentic` sessions shaped like the simulator's:

| Simulator | inference-perf |
| --- | --- |
| 10 to 50 calls, uniform | `turns_per_session`, one call per turn (`tool_loop_depth: 0`) |
| shared prefix 24 000 + initial context 8 000 tokens | system head of `(24 000 + 8 000) x token_scale` tokens |
| context growth 4 000 tokens per call | `input_tokens_per_turn: 4 000 x token_scale`, plus the previous answer |
| 50 output tokens | `output_tokens_per_turn: 50`, `ignore_eos` |
| exponential gap, mean 30 s | `user_think_time_sec: Exponential(1/30)` |
| Poisson arrivals on the schedule | `session_rate` expression, `session_arrivals: poisson` |

Two differences from the simulator:

- **The shared prefix is short.** inference-perf fits each session's system
  head by padding one of its stock system prompts with per-session filler. Only
  the stock prompt is shared between sessions, not 24 000 tokens of it. The rest
  of the head behaves as private initial context. The trap turns on evicting
  private context, so this should not remove it, but the pre-trigger hit rate
  will be lower than the simulator's.
- **Requests are generated sessions, not recorded agent traces.** Replaying
  TraceLab or Terminal-Bench traces is later work.

`token_scale` shrinks every context token count by one factor. Choose it as the
engine's KV cache in tokens over the simulator's 12 000 000, so the working set
meets the cache at the same load as in the model. `worker_max_concurrency` is
set high (1024 per worker), because a client-side queue would hide the overload
from the engine.

## The conversion

`harness-classify` reads `per_request_lifecycle_metrics.json`,
`per_session_lifecycle_metrics.json` and `stage_0_session_lifecycle_metrics.json`
and builds the RunSeries the simulator would have produced, in 60 s bins over
the protocol's clock. Some fields cannot be seen from the client, and are
measured as close to the simulator's definition as it allows:

| RunSeries field | From a real run |
| --- | --- |
| arrival | the session's dispatch (`scheduled_time` of its requests) |
| `hit_rate` | cached over prompt tokens of the calls started in the bin, from the server's `usage.prompt_tokens_details.cached_tokens`. vLLM reports it only with `--enable-prompt-tokens-details`; without it the bin is `None` |
| `ttft_s` | per call, binned by first token |
| `first_call_wait_s` | dispatch to the first token of the first call. The simulator stops at start of service; the client cannot see that, so this adds the first call's prefill |
| `never_started` | sessions whose first call produced no token by run end |
| departures, goodput | sessions the session report marks successful and complete, at their last call's end. Slowdown divides the session's time by its unloaded time: its replayed gaps plus `--unloaded-call-s` per call |
| `working_set_tokens` | the latest call's prompt tokens of every session still live at the bin's end |
| `removed` | always 0: no intervention yet |
| cohorts | completed and good sessions by arrival bin |

A session with no request in the report (dispatched, nothing sent before the
deadline) appears only in the session report, timed by wall clock. It is
placed on stage time by the offset the other sessions share.

## GPU plan

Proposed, not started. Renting a GPU needs your go-ahead on provider and
budget.

- **Engine:** vLLM, one GPU, a 7-8B model with at least 32k context (for
  example Qwen2.5-7B-Instruct, Apache-2.0), prefix caching on,
  `--enable-prompt-tokens-details`. SGLang second, if vLLM reproduces.
- **GPU:** one 80 GB card (H100 or A100). Its KV cache is about a million
  tokens for a 7B model, so `token_scale` near 0.1 and the longest prompt near
  26 000 tokens.
- **Measurements, in order:**
  1. KV cache size in tokens, from vLLM's startup log.
  2. `unloaded_call_s`: median call time at a very low rate with a warm cache
     (about 15 minutes).
  3. lambda_ref: raise a constant session rate step by step, 20 minutes a
     step, until first-call waits grow without bound (about 2 hours). The
     harness has no command for this yet.
  4. The gate: +300 % surge with post-surge rate 0.3 lambda_ref, and its
     no-surge control, one seed each. At 2.5 hours each that is 5 hours.
- **Total:** about 8 GPU-hours plus setup, before any second seed.
- **Success:** the surge run is labelled trapped and its control is not. In
  the simulator, that cell is trapped for 3 seeds of 3.
