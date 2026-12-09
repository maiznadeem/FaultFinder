"""The scheduler and the connection pool, in isolation."""

from __future__ import annotations

import pytest

from faultfinder.sandbox.platform import Database, Pool, PoolTimeout
from faultfinder.sandbox.sim import Scheduler, SimulationError
from faultfinder.sandbox.telemetry import Telemetry


def test_tasks_resume_in_virtual_time_order() -> None:
    sched = Scheduler()
    seen: list[tuple[str, float]] = []

    def task(name: str, nap: float) -> None:
        sched.sleep(nap)
        seen.append((name, sched.now))

    sched.spawn(0, task, "slow", 30)
    sched.spawn(0, task, "fast", 10)
    sched.spawn(5, task, "late", 10)
    sched.run(100)
    assert seen == [("fast", 10), ("late", 15), ("slow", 30)]


def test_ties_resolve_in_scheduling_order() -> None:
    sched = Scheduler()
    seen: list[str] = []
    for name in "abc":
        sched.spawn(1, seen.append, name)
    sched.run(1)
    assert seen == ["a", "b", "c"]


def test_blocking_outside_a_task_is_an_error() -> None:
    with pytest.raises(SimulationError):
        Scheduler().sleep(1)


def _pool(size: int, timeout_ms: float) -> tuple[Scheduler, Pool]:
    sched = Scheduler()
    return sched, Pool(Database(sched), Telemetry(), size, timeout_ms)


def test_pool_hands_freed_connections_to_waiters_in_order() -> None:
    sched, pool = _pool(1, 1_000)
    got: list[tuple[str, float]] = []

    def user(name: str, hold: float) -> None:
        with pool.connection():
            got.append((name, sched.now))
            sched.sleep(hold)

    sched.spawn(0, user, "a", 100)
    sched.spawn(1, user, "b", 100)
    sched.spawn(2, user, "c", 100)
    sched.run(1_000)
    assert got == [("a", 0), ("b", 100), ("c", 200)]
    assert pool.in_use == 0


def test_pool_times_out_waiters() -> None:
    sched, pool = _pool(1, 50)
    outcome: list[str] = []

    def holder() -> None:
        with pool.connection():
            sched.sleep(500)

    def waiter() -> None:
        try:
            with pool.connection():
                outcome.append("got it")
        except PoolTimeout as exc:
            outcome.append(f"timeout at {sched.now:.0f}: {exc}")

    sched.spawn(0, holder)
    sched.spawn(10, waiter)
    sched.run(1_000)
    assert outcome == [
        "timeout at 60: timed out after 50 ms waiting for a database connection (pool size 1, in use 1, waiting 0)"
    ]


def test_leaked_connection_stays_checked_out() -> None:
    sched, pool = _pool(2, 50)

    def leak() -> None:
        pool.acquire()

    sched.spawn(0, leak)
    sched.spawn(1, leak)
    sched.run(10)
    assert pool.in_use == 2


def test_a_finished_simulation_leaves_nothing_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Parked tasks of a finished run form a cycle through suspended greenlets, which the collector never frees; the
    world must end them, or every simulation stays in memory (about 40 MB each)."""
    import gc  # noqa: PLC0415
    import weakref  # noqa: PLC0415

    from faultfinder.evals import dataset  # noqa: PLC0415
    from faultfinder.sandbox import sim  # noqa: PLC0415
    from faultfinder.sandbox.scenario import build  # noqa: PLC0415

    made: list[weakref.ref[Scheduler]] = []
    init = sim.Scheduler.__init__

    def recording(self: Scheduler) -> None:
        init(self)
        made.append(weakref.ref(self))

    monkeypatch.setattr(sim.Scheduler, "__init__", recording)
    build(dataset.by_id()["bundle_discount_keyerror-0"]).run()
    gc.collect()
    assert made and all(ref() is None for ref in made)


def test_closing_a_scheduler_ends_its_parked_tasks_and_runs_their_cleanup() -> None:
    sched = Scheduler()
    cleaned: list[str] = []

    def task(name: str) -> None:
        try:
            sched.park()
        finally:
            cleaned.append(name)

    sched.spawn(0, task, "a")
    sched.spawn(0, task, "b")
    sched.run(0)
    sched.close()
    assert cleaned == ["a", "b"]
