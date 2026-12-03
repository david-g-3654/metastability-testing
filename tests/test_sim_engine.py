import pytest

from trapdoor.sim.engine import EventLoop


def test_events_run_in_time_order():
    loop = EventLoop()
    seen = []
    for t in (5.0, 1.0, 3.0):
        loop.schedule(t, lambda t=t: seen.append(t))
    loop.run(10.0)
    assert seen == [1.0, 3.0, 5.0]


def test_equal_times_run_in_insertion_order():
    loop = EventLoop()
    seen = []
    for name in 'abcde':
        loop.schedule(2.0, lambda name=name: seen.append(name))
    loop.run(3.0)
    assert seen == list('abcde')


def test_run_until_excludes_boundary_event_and_keeps_it_queued():
    loop = EventLoop()
    seen = []
    loop.schedule(1.0, lambda: seen.append(1.0))
    loop.schedule(2.0, lambda: seen.append(2.0))
    loop.run(2.0)
    assert seen == [1.0]
    assert loop.now == 2.0
    assert len(loop) == 1
    loop.run(2.5)
    assert seen == [1.0, 2.0]


def test_clock_advances_to_event_time_and_to_until():
    loop = EventLoop()
    times = []
    loop.schedule(4.0, lambda: times.append(loop.now))
    loop.run(7.0)
    assert times == [4.0]
    assert loop.now == 7.0


def test_events_scheduled_during_run_are_processed():
    loop = EventLoop()
    seen = []

    def first():
        seen.append(('first', loop.now))
        loop.schedule_in(1.5, lambda: seen.append(('second', loop.now)))

    loop.schedule(1.0, first)
    loop.run(5.0)
    assert seen == [('first', 1.0), ('second', 2.5)]


def test_rejects_past_events_and_negative_delays():
    loop = EventLoop()
    loop.run(3.0)
    with pytest.raises(ValueError):
        loop.schedule(2.0, lambda: None)
    with pytest.raises(ValueError):
        loop.schedule_in(-0.1, lambda: None)
    with pytest.raises(ValueError):
        loop.run(1.0)
