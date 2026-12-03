# The inference-perf config for one real-engine run of a Protocol. Stdlib only:
# the config is written as JSON, which is also valid YAML, so inference-perf
# reads it with --config_file.
#
# Sessions come from inference-perf's synthetic_agentic generator, shaped like
# the simulator's: one model call per turn, an exponential think gap between
# turns, a fixed amount of new context per turn, and a system head that opens
# every session. They start on the Protocol's schedule as a Poisson process,
# which needs the session_rate expression and session_arrivals patch to
# inference-perf (see docs/harness.md).
import math
from dataclasses import asdict, dataclass
from typing import Optional

from trapdoor.harness.protocol import Protocol


@dataclass(frozen=True)
class Workload:
    turns_min: int = 10
    turns_max: int = 50
    # Tokens of the system head that opens every session. Only the library's
    # stock system prompt at its start is shared between sessions; the rest is
    # per-session filler, so the head stands for the simulator's shared prefix
    # plus its initial private context.
    head_tokens: int = 32000
    context_growth_tokens: int = 4000
    output_tokens: int = 50
    gap_mean_s: float = 30.0

    def __post_init__(self) -> None:
        if not 1 <= self.turns_min <= self.turns_max:
            raise ValueError('need 1 <= turns_min <= turns_max')
        if self.head_tokens < 0 or self.context_growth_tokens < 1 or self.output_tokens < 1:
            raise ValueError('head_tokens must be >= 0, context_growth_tokens and output_tokens >= 1')
        if not self.gap_mean_s > 0:
            raise ValueError('gap_mean_s must be positive')

    @classmethod
    def from_sim(cls, token_scale: float = 1.0) -> 'Workload':
        """The simulator's default session with every context token count multiplied by token_scale.

        Scaling context and cache capacity by the same factor keeps the ratio
        that decides whether the cache thrashes. Output tokens are not scaled:
        they set decode time, not cache use.
        """
        from trapdoor.sim import SimConfig

        if not token_scale > 0:
            raise ValueError('token_scale must be positive')
        base = SimConfig()
        return cls(
            turns_min=base.turns_min, turns_max=base.turns_max,
            head_tokens=int(round((base.shared_prefix_tokens + base.initial_context_tokens) * token_scale)),
            context_growth_tokens=max(1, int(round(base.context_growth_tokens * token_scale))),
            output_tokens=base.output_tokens, gap_mean_s=base.gap_mean_s,
        )

    def max_prompt_tokens(self) -> int:
        """Prompt tokens of a session's last call at most: head, every turn's input and every earlier answer."""
        return (self.head_tokens + self.turns_max * self.context_growth_tokens
                + (self.turns_max - 1) * self.output_tokens)


def sessions_to_generate(protocol: Protocol) -> int:
    """Sessions to generate: the schedule's expected count with room for Poisson noise.

    A duration-bounded stage replays the corpus once it runs out, each replay
    under a new session id, so running short is not fatal; generating enough
    keeps every session in a run distinct. Four standard deviations plus 10 %.
    """
    expected = protocol.expected_sessions()
    return int(math.ceil(expected * 1.1 + 4 * math.sqrt(expected) + 10))


def inference_perf_config(protocol: Protocol, workload: Workload, *, base_url: str, model: str,
                          tokenizer: str, output_dir: str, server_type: str = 'vllm',
                          num_workers: int = 4, worker_max_concurrency: int = 1024,
                          max_model_len: Optional[int] = None) -> dict:
    """The inference-perf config dict for one run of protocol.

    worker_max_concurrency bounds requests in flight per worker on the client.
    It must be high enough never to bind: a client-side queue would hide the
    overload from the engine, and the trap is the engine's.
    """
    agentic = {
        'num_sessions': sessions_to_generate(protocol),
        'seed': protocol.seed,
        'theme_mix': {'generic': 1.0},
        'fanout_probability': 0.0,
        'tool_loop_depth': '0',
        'tool_catalog_size_per_agent': '0',
        'turns_per_session': 'Min(floor(Uniform(%d, %d)), %d)' % (
            workload.turns_min, workload.turns_max + 1, workload.turns_max),
        'input_tokens_per_turn': str(workload.context_growth_tokens),
        'output_tokens_per_turn': str(workload.output_tokens),
        'shared_system_prompt_len': workload.head_tokens,
        'user_think_time_sec': 'Exponential(1/%.12g)' % workload.gap_mean_s,
    }
    if max_model_len is not None:
        agentic['max_model_len'] = max_model_len
    return {
        'data': {'type': 'synthetic_agentic', 'synthetic_agentic': agentic},
        'load': {
            'type': 'trace_session_replay',
            'stages': [{
                # Open loop: only the schedule decides when sessions start.
                'concurrent_sessions': 0,
                'session_rate': protocol.rate_expression(),
                'session_arrivals': 'poisson',
                'duration': protocol.duration_s,
            }],
            'num_workers': num_workers,
            'worker_max_concurrency': worker_max_concurrency,
            'base_seed': protocol.seed,
        },
        'api': {'type': 'chat', 'streaming': True},
        'server': {'type': server_type, 'model_name': model, 'base_url': base_url, 'ignore_eos': True},
        'tokenizer': {'pretrained_model_name_or_path': tokenizer},
        'report': {
            'request_lifecycle': {
                'summary': True,
                'per_stage': True,
                'per_request': True,
                # info carries the server's usage, where the cached prompt tokens are.
                'per_request_fields': {'request': False, 'response': False, 'response_chunks': False,
                                       'computed_metrics': True},
            },
            'session_lifecycle': {'summary': True, 'per_stage': True, 'per_session': True},
        },
        'storage': {'local_storage': {'path': output_dir}},
    }


def workload_dict(workload: Workload) -> dict:
    return asdict(workload)
