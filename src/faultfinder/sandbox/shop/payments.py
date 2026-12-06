"""Client for the payment provider, with a bounded retry."""

from __future__ import annotations

from faultfinder.sandbox.platform import PaymentDeclined, PaymentTimeout, Runtime


def charge(rt: Runtime, order_id: int, amount_cents: int) -> str:
    settings = rt.config["payments"]
    attempts = settings["max_retries"] + 1
    for attempt in range(1, attempts + 1):
        try:
            return rt.payments.charge(order_id, amount_cents, timeout_ms=settings["timeout_ms"])
        except (PaymentTimeout, PaymentDeclined) as exc:
            rt.log.warning("payments.charge_failed", order_id=order_id, attempt=attempt, error=str(exc))
            if attempt == attempts:
                raise
            rt.sleep_ms(200 * attempt)
    raise AssertionError("unreachable")
