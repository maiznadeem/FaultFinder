"""A deterministic discrete-event scheduler built on greenlets.

The shop service is ordinary synchronous Python. Every call that would block in a real
server (waiting for a database connection, a query, a payment provider, a sleep) parks the
calling greenlet here with a wake-up time on a virtual clock. The scheduler always resumes
the earliest wake-up, so a run is a pure function of its seed: the same scenario yields the
same logs, byte for byte, on any machine, and a thirty-minute incident simulates in seconds.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable
from typing import Any

import greenlet


class SimulationError(RuntimeError):
    """Raised when the scheduler is used incorrectly, for example blocking outside a task."""


_Wake = tuple[float, int, Callable[[], None]]
"""(time, sequence number, what to run). The sequence number is unique, so the heap orders by time, then by the
order events were scheduled, and never compares the callables. A plain tuple compares in C: a run makes millions
of heap comparisons, and a dataclass's ``__lt__`` made each one a Python call."""


class Scheduler:
    """Runs tasks (greenlets) in virtual time. Times are milliseconds."""

    def __init__(self) -> None:
        self.now: float = 0.0
        self._heap: list[_Wake] = []
        self._seq = itertools.count()
        self._main = greenlet.getcurrent()
        self._tasks: list[greenlet.greenlet] = []

    def close(self) -> None:
        """End every task still waiting and drop the queue; the scheduler cannot run again.

        When a run stops, servers, workers and requests are still parked, and the queue still holds their wake-ups,
        so a finished world is a reference cycle through suspended greenlets, which Python's collector never frees:
        every simulation used to stay in memory (about 40 MB each), and a full test run outgrew a 16 GB CI runner.
        Ending a task raises ``GreenletExit`` in it, so its ``finally`` blocks run; whatever they record comes after
        the run, so ``world.simulate`` copies what it returns first. Call it on the thread that ran the scheduler.
        """
        self._heap.clear()
        for task in self._tasks:
            if not task.dead:
                try:
                    task.throw()
                except Exception:  # a task's cleanup failing must not stop the others ending
                    continue
        self._tasks.clear()

    def call_at(self, at: float, fire: Callable[[], None]) -> None:
        """Run ``fire`` on the scheduler's own stack at virtual time ``at``."""
        if at < self.now:
            raise SimulationError(f"cannot schedule in the past ({at} < {self.now})")
        heapq.heappush(self._heap, (at, next(self._seq), fire))

    def spawn(self, at: float, fn: Callable[..., Any], *args: Any) -> None:
        """Start ``fn(*args)`` as a new task at time ``at``."""
        task = greenlet.greenlet(lambda _start: fn(*args), parent=self._main)
        self._tasks.append(task)
        self.call_at(at, lambda: self._resume(task, None))

    def _resume(self, task: greenlet.greenlet, value: object) -> None:
        if not task.dead:
            task.switch(value)

    def park(self) -> object:
        """Suspend the current task until something resumes it; returns the value it was given."""
        current = greenlet.getcurrent()
        if current is self._main:
            raise SimulationError("park() called outside a simulated task")
        return self._main.switch()

    def wake(self, task: greenlet.greenlet, value: object = None, *, delay: float = 0.0) -> None:
        """Schedule a parked task to resume with ``value`` after ``delay`` ms."""
        self.call_at(self.now + delay, lambda: self._resume(task, value))

    def sleep(self, ms: float) -> None:
        """Block the current task for ``ms`` of virtual time."""
        if ms < 0:
            raise SimulationError(f"negative sleep: {ms}")
        self.wake(greenlet.getcurrent(), delay=ms)
        self.park()

    def current(self) -> greenlet.greenlet:
        return greenlet.getcurrent()

    def run(self, until: float) -> None:
        """Process events up to and including virtual time ``until``."""
        while self._heap and self._heap[0][0] <= until:
            self.now, _, fire = heapq.heappop(self._heap)
            fire()
        self.now = max(self.now, until)
