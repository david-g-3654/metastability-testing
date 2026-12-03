import json
import os

import pytest

from trapdoor.cli import main
from trapdoor.harness import (Protocol, Workload, convert_run, inference_perf_config, load_sessions,
                              read_protocol, run_series, sessions_to_generate, surge_protocol, write_plan)
from trapdoor.harness.convert import PER_REQUEST, PER_SESSION, STAGE_SESSIONS, unloaded_session_s
from trapdoor.sim import surge_by_load

ORIGIN = 5000.0  # perf_counter at stage start in the fake reports
WALL = 1.8e9  # time.time() at stage start in the fake reports

SHORT = Protocol(reference_rate_per_s=1.0, segments=((0.0, 600.0, 0.5), (600.0, 1200.0, 1.5)),
                 surge_start_s=600.0, surge_end_s=1200.0, scenario='short', seed=4)


# --- Protocol ---------------------------------------------------------------

def test_surge_protocol_rescales_the_simulated_schedule_to_the_engine():
    sim = surge_by_load(0, 3.0, 0.3)
    protocol = surge_protocol(0.2, 3.0, 0.3)
    scale = 0.2 / sim.reference_rate_per_s
    assert [(a, b) for a, b, _ in protocol.segments] == [(a, b) for a, b, _ in sim.rate_segments()]
    for (_, _, real), (_, _, model) in zip(protocol.segments, sim.rate_segments()):
        assert real == pytest.approx(model * scale, rel=1e-12)
    # Base 0.5 lambda_ref, surge +300 %, post-surge 0.3 lambda_ref.
    assert [r for _, _, r in protocol.segments] == pytest.approx([0.1, 0.4, 0.06], rel=1e-12)
    assert (protocol.surge_start_s, protocol.surge_end_s) == (sim.surge_start_s, sim.surge_end_s)
    assert protocol.duration_s == sim.duration_s


def test_control_keeps_the_window_at_the_base_rate():
    protocol = surge_protocol(0.2, 3.0, 0.3, control=True)
    assert protocol.segments[1][2] == pytest.approx(0.1)
    assert protocol.surge_start_s is not None


def test_rate_expression_is_a_piecewise_over_t():
    assert SHORT.rate_expression() == 'Piecewise((0.5, t < 600), (1.5, True))'
    single = Protocol(reference_rate_per_s=1.0, segments=((0.0, 60.0, 0.25),))
    assert single.rate_expression() == 'Piecewise((0.25, True))'


def test_mean_rate_and_expected_sessions():
    assert SHORT.mean_rate(0, 600) == 0.5
    assert SHORT.mean_rate(300, 900) == pytest.approx(1.0)
    assert SHORT.expected_sessions() == pytest.approx(1200.0)


def test_protocol_round_trips_through_its_dict():
    assert Protocol.from_dict(json.loads(SHORT.dumps())) == SHORT


@pytest.mark.parametrize('kwargs', [
    dict(reference_rate_per_s=0.0, segments=((0.0, 1.0, 1.0),)),
    dict(reference_rate_per_s=1.0, segments=()),
    dict(reference_rate_per_s=1.0, segments=((1.0, 2.0, 1.0),)),
    dict(reference_rate_per_s=1.0, segments=((0.0, 1.0, 1.0), (2.0, 3.0, 1.0))),
    dict(reference_rate_per_s=1.0, segments=((0.0, 1.0, -1.0),)),
    dict(reference_rate_per_s=1.0, segments=((0.0, 1.0, 1.0),), surge_start_s=0.0),
])
def test_bad_protocols_rejected(kwargs):
    with pytest.raises(ValueError):
        Protocol(**kwargs)


# --- inference-perf config --------------------------------------------------

def test_config_runs_the_schedule_open_loop_with_poisson_starts():
    config = inference_perf_config(SHORT, Workload(), base_url='http://e:8000', model='m', tokenizer='tok',
                                   output_dir='/out')
    stage, = config['load']['stages']
    assert stage == {'concurrent_sessions': 0, 'session_rate': SHORT.rate_expression(),
                     'session_arrivals': 'poisson', 'duration': 1200.0}
    assert config['load']['base_seed'] == 4
    agentic = config['data']['synthetic_agentic']
    assert agentic['num_sessions'] == sessions_to_generate(SHORT) > SHORT.expected_sessions()
    assert agentic['tool_loop_depth'] == '0' and agentic['fanout_probability'] == 0.0
    assert agentic['user_think_time_sec'] == 'Exponential(1/30)'
    assert agentic['turns_per_session'] == 'Min(floor(Uniform(10, 51)), 50)'
    assert config['server']['ignore_eos'] is True
    assert config['report']['session_lifecycle']['per_session'] is True
    assert config['report']['request_lifecycle']['per_request_fields']['computed_metrics'] is True
    assert 'max_model_len' not in agentic


def test_workload_from_sim_scales_context_tokens_only():
    workload = Workload.from_sim(0.1)
    assert workload.head_tokens == 3200  # (24000 shared + 8000 initial) * 0.1
    assert workload.context_growth_tokens == 400
    assert workload.output_tokens == 50 and workload.turns_max == 50
    assert workload.max_prompt_tokens() == 3200 + 50 * 400 + 49 * 50


def test_write_plan_writes_protocol_and_config(tmp_path):
    config = write_plan(str(tmp_path), SHORT, Workload(), base_url='u', model='m', tokenizer='t')
    assert read_protocol(str(tmp_path)) == SHORT
    with open(os.path.join(str(tmp_path), 'inference-perf.yaml')) as f:
        assert json.load(f) == config
    assert config['storage']['local_storage']['path'] == os.path.join(str(tmp_path), 'reports')


# --- Converter --------------------------------------------------------------

def _request(sid, arrival, start, ttft, end, prompt=1000, cached=900, itls=(0.02,) * 9, error=None):
    usage = {'prompt_tokens': prompt, 'completion_tokens': 10}
    if cached is not None:
        usage['prompt_tokens_details'] = {'cached_tokens': cached}
    return {
        'session_id': sid, 'scheduled_time': ORIGIN + arrival, 'start_time': ORIGIN + start,
        'end_time': ORIGIN + end, 'error': error, 'stage_id': 0,
        'computed_metrics': None if ttft is None else {'time_to_first_token': ttft,
                                                       'inter_token_latencies': list(itls)},
        'info': {'response_metrics': {'server_usage': usage}},
    }


def _session_record(sid, arrival, events, completed, truncated=False):
    return {'session_id': sid, 'start_time': WALL + arrival, 'num_events': events,
            'num_events_completed': completed, 'truncated': truncated,
            'success': None if truncated else completed == events}


def _write_reports(directory, requests, sessions, origin=ORIGIN):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, PER_REQUEST), 'w') as f:
        json.dump(requests, f)
    with open(os.path.join(directory, PER_SESSION), 'w') as f:
        json.dump(sessions, f)
    meta = {'stage_id': 0, 'actual_duration': 1200.0}
    if origin is not None:
        meta['start_perf_counter'] = origin
    with open(os.path.join(directory, STAGE_SESSIONS), 'w') as f:
        json.dump({'stage_metadata': meta}, f)


def _fixture(tmp_path):
    # a: arrives 10 s, two fast calls with a 30 s gap, done at 41 s: good.
    # b: arrives 70 s, two calls, done at 400 s: far slower than its unloaded time.
    # c: arrives 130 s, first call errors before a first token: never started.
    # d: arrives 650 s (in the surge), still running at the deadline: truncated.
    # e: dispatched at 1190 s, no request sent: only in the session report.
    requests = [
        _request('a', 10, 10.0, 0.2, 10.5), _request('a', 10, 40.5, 0.2, 41.0, prompt=1100, cached=1050),
        _request('b', 70, 70.0, 100.0, 200.0), _request('b', 70, 230.0, 100.0, 400.0, itls=(0.2,) * 9),
        _request('c', 130, 130.0, None, 160.0, cached=None, error={'error_type': 'Timeout'}),
        _request('d', 650, 650.0, 0.3, 651.0, prompt=3000, cached=0),
    ]
    sessions = [_session_record('a', 10, 2, 2), _session_record('b', 70, 2, 2), _session_record('c', 130, 3, 0),
                _session_record('d', 650, 5, 1, truncated=True), _session_record('e', 1190, 4, 0, truncated=True)]
    _write_reports(str(tmp_path), requests, sessions)
    return str(tmp_path)


def test_load_sessions_places_everything_on_stage_time(tmp_path):
    sessions, actual = load_sessions(_fixture(tmp_path))
    by = dict((s.session_id, s) for s in sessions)
    assert actual == 1200.0
    assert by['a'].arrival == 10 and [c.start for c in by['a'].calls] == [10.0, 40.5]
    assert by['a'].calls[0].first_token == pytest.approx(10.2)
    assert by['a'].completed and by['b'].completed
    assert not by['c'].completed and not by['d'].completed
    # e sent nothing: placed by the wall-clock offset the other sessions share.
    assert by['e'].arrival == pytest.approx(1190) and by['e'].calls == []


def test_a_run_without_the_stage_start_is_refused(tmp_path):
    _write_reports(str(tmp_path), [], [], origin=None)
    with pytest.raises(ValueError, match='start_perf_counter'):
        load_sessions(str(tmp_path))


def test_unloaded_time_is_gaps_plus_unloaded_calls(tmp_path):
    by = dict((s.session_id, s) for s in load_sessions(_fixture(tmp_path))[0])
    assert unloaded_session_s(by['a'], 0.5) == pytest.approx(30.0 + 2 * 0.5)


def test_run_series_bins_the_fixture(tmp_path):
    series = convert_run(_fixture(tmp_path), SHORT, cache_capacity_tokens=1e6, unloaded_call_s=0.5)
    per_bin = 3600.0 / 60.0
    count = lambda values: [round(v / per_bin) for v in values]  # noqa: E731
    assert len(series.t) == 20 and series.bin_s == 60.0
    assert count(series.arrivals_per_hour)[:3] == [1, 1, 1] and count(series.arrivals_per_hour)[10] == 1
    assert count(series.arrivals_per_hour)[19] == 1  # e
    assert sum(count(series.arrivals_per_hour)) == 5
    assert count(series.never_started_per_hour)[2] == 1 and count(series.never_started_per_hour)[19] == 1
    assert sum(count(series.never_started_per_hour)) == 2
    # a departs in bin 0 and is good; b departs in bin 6, slowdown 330 / 61, so not good.
    assert count(series.departures_per_hour)[0] == 1 and count(series.departures_per_hour)[6] == 1
    assert sum(count(series.goodput_per_hour)) == 1 and count(series.goodput_per_hour)[0] == 1
    assert count(series.departures_by_arrival_per_hour)[:2] == [1, 1]
    assert count(series.goodput_by_arrival_per_hour)[:2] == [1, 0]
    # Bin 0: a's two calls, (900 + 1050) / (1000 + 1100). Bin 2 has only c, which reports no cache use.
    assert series.hit_rate[0] == pytest.approx(1950 / 2100)
    assert series.hit_rate[2] is None
    assert series.hit_rate[10] == 0.0
    assert series.ttft_s[0] == pytest.approx((0.2, 0.2))
    assert series.first_call_wait_s[0] == pytest.approx((0.2,))
    assert series.first_call_wait_s[2] == pytest.approx((100.0,))  # b's first token at 170 s
    assert series.offered_per_hour[0] == 1800.0 and series.offered_per_hour[10] == 5400.0
    # d is live from 650 s on, its only call 3000 prompt tokens.
    assert series.working_set_tokens[10] == 3000 and series.working_set_tokens[18] == 3000
    assert series.reference_rate_per_hour == 3600.0
    assert (series.surge_start_s, series.surge_end_s) == (600.0, 1200.0)


def test_run_series_needs_whole_bins(tmp_path):
    sessions, _ = load_sessions(_fixture(tmp_path))
    with pytest.raises(ValueError, match='whole number of bins'):
        run_series(sessions, SHORT, cache_capacity_tokens=1.0, unloaded_call_s=1.0, bin_s=70.0)


# --- CLI --------------------------------------------------------------------

def _steady_run(directory, protocol, period_s=20.0):
    # One quick two-call session every period_s across the whole protocol: a healthy engine.
    requests, sessions = [], []
    k = 0
    t = 5.0
    while t < protocol.duration_s - 60:
        sid = 's%d' % k
        requests += [_request(sid, t, t, 0.1, t + 0.3), _request(sid, t, t + 10.3, 0.1, t + 10.6)]
        sessions.append(_session_record(sid, t, 2, 2))
        k += 1
        t += period_s
    _write_reports(directory, requests, sessions)


def test_harness_plan_then_classify(tmp_path, capsys):
    plan = str(tmp_path / 'plan')
    assert main(['harness-plan', '--out', plan, '--lref', '0.05', '--surge', '1', '--post', '0.5',
                 '--base-url', 'http://e:8000', '--model', 'm', '--tokenizer', 't', '--token-scale', '0.1']) == 0
    assert 'Piecewise' in capsys.readouterr().out
    protocol = read_protocol(plan)
    reports = str(tmp_path / 'reports')
    _steady_run(reports, protocol)
    assert main(['harness-classify', reports, '--plan', plan, '--cache-capacity-tokens', '100000',
                 '--unloaded-call-s', '0.3', '--json']) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['label'] == 'healthy'
    assert out['statistics']['reference_rate_per_hour'] == pytest.approx(180.0)


def test_harness_classify_reports_a_bad_run_dir(tmp_path, capsys):
    plan = str(tmp_path / 'plan')
    write_plan(plan, SHORT, Workload(), base_url='u', model='m', tokenizer='t')
    assert main(['harness-classify', str(tmp_path / 'missing'), '--plan', plan,
                 '--cache-capacity-tokens', '1', '--unloaded-call-s', '1']) == 2
    assert 'error' in capsys.readouterr().err
