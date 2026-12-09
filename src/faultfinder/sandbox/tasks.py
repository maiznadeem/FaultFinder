"""A thread pool for shop code that runs its work as tasks on the simulator's virtual clock.

The shop runs on greenlets driven by one scheduler, so a real ``concurrent.futures.ThreadPoolExecutor`` cannot
work there: a worker thread that blocks (a partner call, a pool wait) would have to switch to a greenlet that
belongs to another thread, and greenlet refuses. Yet a thread pool around blocking calls is the ordinary way to
raise a service's throughput, and a fix that uses one should be judged on what it does, not on the simulator's
plumbing. This module gives shop code the same small interface (``submit``, ``map``, ``shutdown`` and the
context manager), with each submitted call running as a simulator task. ``max_workers`` bounds how many run at
once, as it bounds threads. A run stays a pure function of its seed: tasks start in submission order.

Only shop code that is given this pool (``WorldSpec.thread_pools``) can import it; everything else sees the
loader's usual refusal, so recorded verdicts do not change.
"""

from __future__ import annotations

import types
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import greenlet

from faultfinder.sandbox.sim import Scheduler

_PENDING = object()


class Future:
    """The result of one submitted call. ``result()`` blocks the calling task until the call has finished."""

    def __init__(self, scheduler: Scheduler) -> None:
        self._scheduler = scheduler
        self._value: object = _PENDING
        self._error: BaseException | None = None
        self._waiters: list[greenlet.greenlet] = []

    def done(self) -> bool:
        return self._value is not _PENDING or self._error is not None

    def result(self) -> Any:
        self._wait()
        if self._error is not None:
            raise self._error
        return self._value

    def exception(self) -> BaseException | None:
        self._wait()
        return self._error

    def _wait(self) -> None:
        if not self.done():
            self._waiters.append(self._scheduler.current())
            self._scheduler.park()

    def _settle(self, value: object, error: BaseException | None) -> None:
        self._value, self._error = (None, error) if error is not None else (value, None)
        for waiter in self._waiters:
            self._scheduler.wake(waiter)
        self._waiters.clear()


class ThreadPoolExecutor:
    """``concurrent.futures.ThreadPoolExecutor``'s common interface, on simulator tasks."""

    def __init__(self, scheduler: Scheduler, max_workers: int | None = None) -> None:
        if max_workers is not None and max_workers <= 0:
            raise ValueError("max_workers must be greater than 0")
        self._scheduler = scheduler
        self._max_workers = max_workers or 8
        self._running = 0
        self._queue: deque[tuple[Future, Callable[[], object]]] = deque()
        self._all: list[Future] = []
        self._shut = False

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        if self._shut:
            raise RuntimeError("cannot schedule new futures after shutdown")
        future = Future(self._scheduler)
        self._all.append(future)
        self._queue.append((future, lambda: fn(*args, **kwargs)))
        self._start_workers()
        return future

    def map(self, fn: Callable[..., Any], *iterables: Iterable[Any]) -> Iterator[Any]:
        futures = [self.submit(fn, *args) for args in zip(*iterables, strict=False)]
        return (future.result() for future in futures)

    def shutdown(self, wait: bool = True) -> None:
        self._shut = True
        if wait:
            for future in self._all:
                future._wait()

    def __enter__(self) -> ThreadPoolExecutor:
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown(wait=True)

    def _start_workers(self) -> None:
        while self._queue and self._running < self._max_workers:
            self._running += 1
            self._scheduler.spawn(self._scheduler.now, self._work)

    def _work(self) -> None:
        while self._queue:
            future, call = self._queue.popleft()
            try:
                value, error = call(), None
            except Exception as exc:
                value, error = None, exc
            future._settle(value, error)
        self._running -= 1


def futures_facade(scheduler: Scheduler) -> types.ModuleType:
    """The ``concurrent.futures`` shop code sees when its world allows thread pools."""

    def executor(max_workers: int | None = None, **_ignored: object) -> ThreadPoolExecutor:
        return ThreadPoolExecutor(scheduler, max_workers)

    facade = types.ModuleType("concurrent.futures")
    facade.ThreadPoolExecutor = executor  # type: ignore[attr-defined]
    facade.Future = Future  # type: ignore[attr-defined]
    return facade
