"""Route table and the mapping from exceptions to HTTP status codes."""

from __future__ import annotations

from collections.abc import Callable

from faultfinder.sandbox.platform import BadRequest, NotFound, PaymentDeclined, PaymentTimeout, PoolTimeout

from . import api

ROUTES: dict[str, Callable[..., dict[str, object]]] = {
    "GET /products/{id}": api.get_product,
    "GET /orders": api.list_orders,
    "POST /checkout": api.checkout,
}

STATUS_FOR: tuple[tuple[type[Exception], int], ...] = (
    (BadRequest, 400),
    (NotFound, 404),
    (PaymentTimeout, 502),
    (PaymentDeclined, 502),
    (PoolTimeout, 503),
)


def status_for(exc: Exception) -> int:
    for kind, status in STATUS_FOR:
        if isinstance(exc, kind):
            return status
    return 500
