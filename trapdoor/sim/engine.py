# Minimal deterministic discrete-event loop on heapq (stands in for SimPy, which
# is not a dependency). Events at equal times run in scheduling order.
import heapq
from typing import Any, Callable, List, Tuple

Callback = Callable[[], Any]


class EventLoop:
    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)
        self._seq = 0
        self._heap = []  # type: List[Tuple[float, int, Callback]]

    @property
    def now(self) -> float:
        return self._now

    def __len__(self) -> int:
        return len(self._heap)

    def schedule(self, time: float, callback: Callback) -> None:
        """Run callback at absolute time `time` (must not be in the past)."""
        if time < self._now:
            raise ValueError('cannot schedule at %r: clock is already at %r' % (time, self._now))
        heapq.heappush(self._heap, (float(time), self._seq, callback))
        self._seq += 1

    def schedule_in(self, delay: float, callback: Callback) -> None:
        if delay < 0:
            raise ValueError('delay must be non-negative, got %r' % (delay,))
        self.schedule(self._now + delay, callback)

    def run(self, until: float) -> None:
        """Process every event with time < until, then set the clock to until.

        Events at exactly `until` stay queued; they belong to the next interval.
        """
        if until < self._now:
            raise ValueError('cannot run backwards to %r from %r' % (until, self._now))
        heap = self._heap
        while heap and heap[0][0] < until:
            time, _, callback = heapq.heappop(heap)
            self._now = time
            callback()
        self._now = float(until)
