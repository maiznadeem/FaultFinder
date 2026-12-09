"""A thread pool in shop code must be judged on what it does, not refused by the simulator's plumbing.

Recorded fixes of ``new_partner_saturates_exports`` deliver the exports batch with a ``ThreadPoolExecutor``.
Without ``WorldSpec.thread_pools`` the loader refuses the import and the worker crashes on every pass; with it,
the pool runs on simulator tasks and the fix is judged on throughput.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from faultfinder.evals.dataset import minefield_cases
from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.loader import ForbiddenImport, ShopVersion
from faultfinder.sandbox.scenario import build, verify_fix
from faultfinder.sandbox.sim import Scheduler
from faultfinder.sandbox.tasks import ThreadPoolExecutor, futures_facade


def _in_task(scheduler: Scheduler, body: object) -> None:
    scheduler.spawn(0, body)  # type: ignore[arg-type]
    scheduler.run(60_000)


def test_pool_runs_blocking_calls_side_by_side_up_to_max_workers() -> None:
    scheduler = Scheduler()
    finished: dict[int, float] = {}
    out: list[object] = []

    def call(i: int) -> int:
        scheduler.sleep(100)
        finished[i] = scheduler.now
        return i * i

    def body() -> None:
        with ThreadPoolExecutor(scheduler, max_workers=4) as pool:
            out.append(list(pool.map(call, range(8))))
        out.append(scheduler.now)

    _in_task(scheduler, body)
    assert out == [[i * i for i in range(8)], 200.0]  # two rounds of four, results in submission order
    assert sorted(finished.values()) == [100.0] * 4 + [200.0] * 4


def test_a_failed_call_raises_from_its_result_and_the_others_still_finish() -> None:
    scheduler = Scheduler()
    seen: list[object] = []

    def call(i: int) -> int:
        scheduler.sleep(10)
        if i == 1:
            raise ValueError("partner said no")
        return i

    def body() -> None:
        with ThreadPoolExecutor(scheduler, max_workers=2) as pool:
            futures = [pool.submit(call, i) for i in range(3)]
        for future in futures:
            try:
                seen.append(future.result())
            except ValueError as exc:
                seen.append(str(exc))

    _in_task(scheduler, body)
    assert seen == [0, "partner said no", 2]


def test_shop_code_imports_the_pool_only_where_the_world_offers_it() -> None:
    files = {"shop/__init__.py": "", "shop/fan.py": "from concurrent.futures import ThreadPoolExecutor\n"}
    refused = ShopVersion(files)
    try:
        with pytest.raises(ForbiddenImport):
            refused.module("fan")
    finally:
        refused.unload()
    offered = ShopVersion(files, {"concurrent.futures": lambda: futures_facade(Scheduler())})
    try:
        assert callable(offered.module("fan").ThreadPoolExecutor)
    finally:
        offered.unload()


_RECORDED_FIX = (  # claude-sonnet-5-5, v1.4, new_partner_saturates_exports-L1-0, sample 0, as recorded
    Edit(
        path="shop/exports.py",
        old="    for event in batch:\n        deliver(rt, event)\n    return bool(batch)\n",
        new="    from concurrent.futures import ThreadPoolExecutor\n\n"
        "    with ThreadPoolExecutor(max_workers=4) as pool:\n"
        "        list(pool.map(lambda event: deliver(rt, event), batch))\n"
        "    return bool(batch)\n",
    ),
)


@pytest.mark.slow
def test_a_concurrent_exports_fix_drains_the_outbox_only_where_thread_pools_run() -> None:
    case = next(c for c in minefield_cases() if c.id == "new_partner_saturates_exports-L1-0")
    scenario = build(case)
    incident, _ = scenario.run()
    refused = verify_fix(scenario, incident, _RECORDED_FIX)
    assert (refused.healthy, refused.detail) == (False, "still alerting after the fix: OutboxBacklog")
    threaded = replace(scenario, spec=replace(scenario.spec, thread_pools=True))
    assert verify_fix(threaded, incident, _RECORDED_FIX).healthy
