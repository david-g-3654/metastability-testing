# Named presets for the four regimes. The SEAM 5 regime contract is checked in
# tests/test_sim_regimes.py; docs/simulator.md explains each choice.
from dataclasses import replace
from typing import Tuple

from trapdoor.sim.config import SimConfig

SCENARIOS = ('healthy', 'recovering', 'overloaded', 'trapped')  # type: Tuple[str, ...]

# The trapped preset is the reference workload; the others are derived from it.
_TRAPPED = SimConfig(
    scenario='trapped',
    duration_s=6000.0,
    bin_s=60.0,
    base_rate_per_s=0.5,
    surge_factor=4.0,
    surge_start_s=1800.0,
    surge_end_s=2400.0,
    post_surge_factor=1.0,
    turns_min=16,
    turns_max=16,
    initial_context_tokens=4000,
    context_growth_tokens=2000,
    gap_mean_s=5.0,
    num_slots=16,
    prefill_tokens_per_s=9000.0,
    decode_s=0.8,
    cache_capacity_tokens=1800000.0,
    slowdown_limit=4.0,
)


def without_surge(config: SimConfig, name: str) -> SimConfig:
    """`config` with its surge removed and nothing else changed."""
    return replace(config, scenario=name, surge_factor=1.0, surge_start_s=None,
                   surge_end_s=None, post_surge_factor=1.0)


_PRESETS = {
    'trapped': _TRAPPED,
    'healthy': without_surge(_TRAPPED, 'healthy'),
    'recovering': replace(_TRAPPED, scenario='recovering', cache_capacity_tokens=3.6e7),
    'overloaded': replace(without_surge(_TRAPPED, 'overloaded'), base_rate_per_s=1.25),
}


def scenario(name: str, seed: int = 0) -> SimConfig:
    """The preset SimConfig for a named regime, with the given seed."""
    if name not in _PRESETS:
        raise ValueError('unknown scenario %r; valid names: %s' % (name, ', '.join(SCENARIOS)))
    return replace(_PRESETS[name], seed=seed)
