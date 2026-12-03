# Named presets for the four regimes and the three interventions. The SEAM 4
# regime contract is checked in tests/test_sim_regimes.py and
# tests/test_sim_interventions.py; docs/simulator.md explains each choice.
from dataclasses import replace
from typing import Tuple

from trapdoor.sim.config import SimConfig

SCENARIOS = ('healthy', 'recovering', 'overloaded', 'trapped')  # type: Tuple[str, ...]
INTERVENTIONS = ('kill_surge_sessions', 'post_surge_low', 'post_surge_high')  # type: Tuple[str, ...]

# Post-surge arrival rate as a fraction of lambda_ref in the two post-surge interventions.
POST_SURGE_LOW_FRACTION = 0.1
POST_SURGE_HIGH_FRACTION = 0.2
# Every bin from kill + KILL_RECOVERY_BOUND_S on is back to normal in the kill intervention.
KILL_RECOVERY_BOUND_S = 300.0

# Workload shared by every preset (the SimConfig defaults); lambda_ref follows from it.
_WORKLOAD = SimConfig()
REFERENCE_RATE_PER_S = _WORKLOAD.warm_critical_rate_per_s()
BASE_RATE_PER_S = 0.5 * REFERENCE_RATE_PER_S

# The trapped preset is the reference run; the others are derived from it.
_TRAPPED = replace(
    _WORKLOAD,
    scenario='trapped',
    duration_s=6000.0,
    bin_s=60.0,
    base_rate_per_s=BASE_RATE_PER_S,
    reference_rate_per_s=REFERENCE_RATE_PER_S,
    surge_factor=5.0,
    surge_start_s=1800.0,
    surge_end_s=2400.0,
    post_surge_factor=1.0,
)

_KILL_AT_S = 3000.0
# The post-surge interventions run longer than the trapped preset so a drain
# at 0.1 lambda_ref can finish inside the run.
_POST_SURGE_DURATION_S = 15000.0


def without_surge(config: SimConfig, name: str) -> SimConfig:
    """`config` with its surge removed and nothing else changed."""
    return replace(config, scenario=name, surge_factor=1.0, surge_start_s=None,
                   surge_end_s=None, post_surge_factor=1.0)


_PRESETS = {
    'trapped': _TRAPPED,
    'healthy': without_surge(_TRAPPED, 'healthy'),
    # A cache too large to thrash and a 20-minute surge: the backlog drains at
    # the warm-cache rate and the run ends while it is still draining.
    'recovering': replace(_TRAPPED, scenario='recovering', cache_capacity_tokens=1e9,
                          surge_end_s=3000.0),
    # A step to 1.4 lambda_ref at surge_start_s that never ends, with a cache
    # too large to thrash: overloaded with cache reuse retained. The analytic
    # lambda_ref is 10-13 % below the measured overload rate, so 1.4 lambda_ref
    # is about 1.25 times the measured rate (1.25 lambda_ref was too close).
    'overloaded': replace(_TRAPPED, scenario='overloaded', cache_capacity_tokens=1e9,
                          surge_factor=2.8, post_surge_factor=2.8),
}


def scenario(name: str, seed: int = 0) -> SimConfig:
    """The preset SimConfig for a named regime, with the given seed."""
    if name not in _PRESETS:
        raise ValueError('unknown scenario %r; valid names: %s' % (name, ', '.join(SCENARIOS)))
    return replace(_PRESETS[name], seed=seed)


def with_post_surge_rate(config: SimConfig, reference_fraction: float) -> SimConfig:
    """`config` with post-surge arrivals at reference_fraction * lambda_ref."""
    if not config.has_surge:
        raise ValueError('with_post_surge_rate needs a config with a surge')
    if config.reference_rate_per_s is None:
        raise ValueError('with_post_surge_rate needs reference_rate_per_s')
    factor = reference_fraction * config.reference_rate_per_s / config.base_rate_per_s
    return replace(config, post_surge_factor=factor)


def intervention(name: str, seed: int = 0) -> SimConfig:
    """The trapped preset with one control applied, with the given seed."""
    trapped = scenario('trapped', seed)
    if name == 'kill_surge_sessions':
        return replace(trapped, scenario=name, kill_surge_sessions_at_s=_KILL_AT_S)
    if name == 'post_surge_low':
        fraction = POST_SURGE_LOW_FRACTION
    elif name == 'post_surge_high':
        fraction = POST_SURGE_HIGH_FRACTION
    else:
        raise ValueError('unknown intervention %r; valid names: %s'
                         % (name, ', '.join(INTERVENTIONS)))
    return replace(with_post_surge_rate(trapped, fraction), scenario=name,
                   duration_s=_POST_SURGE_DURATION_S)
