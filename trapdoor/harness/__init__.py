# Real-engine harness: the surge protocol as an inference-perf run, and the
# run's reports back into a RunSeries. Stdlib only. See docs/harness.md.
import json
import os

from trapdoor.harness.convert import convert_run, load_sessions, run_series
from trapdoor.harness.protocol import Protocol, surge_protocol
from trapdoor.harness.run_config import Workload, inference_perf_config, sessions_to_generate

PROTOCOL_FILE = 'protocol.json'
CONFIG_FILE = 'inference-perf.yaml'


def write_plan(plan_dir: str, protocol: Protocol, workload: Workload, **config_kwargs: object) -> dict:
    """Write protocol.json and inference-perf.yaml (JSON, which YAML reads) into plan_dir.

    Returns the inference-perf config. Reports go to plan_dir/reports unless
    output_dir is given.
    """
    os.makedirs(plan_dir, exist_ok=True)
    config_kwargs.setdefault('output_dir', os.path.join(os.path.abspath(plan_dir), 'reports'))
    config = inference_perf_config(protocol, workload, **config_kwargs)
    with open(os.path.join(plan_dir, PROTOCOL_FILE), 'w') as f:
        record = protocol.to_dict()
        record['workload'] = dict(workload.__dict__)
        f.write(json.dumps(record, indent=2, sort_keys=True) + '\n')
    with open(os.path.join(plan_dir, CONFIG_FILE), 'w') as f:
        f.write(json.dumps(config, indent=2) + '\n')
    return config


def read_protocol(plan_dir: str) -> Protocol:
    with open(os.path.join(plan_dir, PROTOCOL_FILE)) as f:
        return Protocol.from_dict(json.load(f))


__all__ = ['CONFIG_FILE', 'PROTOCOL_FILE', 'Protocol', 'Workload', 'convert_run', 'inference_perf_config',
           'load_sessions', 'read_protocol', 'run_series', 'sessions_to_generate', 'surge_protocol', 'write_plan']
