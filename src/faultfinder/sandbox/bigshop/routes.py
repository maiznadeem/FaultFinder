"""Route table and the mapping from exceptions to HTTP status codes."""

from __future__ import annotations

from collections.abc import Callable

from faultfinder.sandbox.platform import BadRequest, NotFound, PaymentDeclined, PaymentTimeout, PoolTimeout

from . import (
    accounts,
    admin,
    api,
    availability,
    carts,
    feeds,
    giftcards,
    loyalty,
    preferences,
    related,
    returns,
    reviews,
    search,
    webhooks,
    wishlist,
)
from .errors import Conflict, Forbidden, ShippingUnavailable, TooManyRequests

ROUTES: dict[str, Callable[..., dict[str, object]]] = {
    "GET /health": lambda rt: {"status": "ok"},
    "GET /products/{id}": api.get_product,
    "GET /products/{id}/reviews": reviews.list_reviews,
    "GET /products/{id}/availability": availability.availability,
    "GET /products/{id}/related": related.related,
    "POST /reviews": reviews.submit_review,
    "GET /search": search.search,
    "GET /orders": api.list_orders,
    "POST /cart/quote": carts.quote,
    "POST /checkout": api.checkout,
    "GET /wishlist": wishlist.show,
    "POST /wishlist": wishlist.add,
    "GET /wishlist/shared/{token}": wishlist.shared,
    "GET /account": accounts.overview,
    "GET /account/points": loyalty.summary,
    "GET /account/preferences": preferences.show,
    "POST /account/preferences": preferences.update,
    "GET /returns": returns.list_returns,
    "POST /returns": returns.request_return,
    "GET /giftcards/{code}": giftcards.balance,
    "GET /feeds/products": feeds.product_feed,
    "POST /webhooks/carrier": webhooks.carrier_update,
    "GET /admin/reports/daily": admin.daily_report,
}

# First match wins, so subclasses come before the classes they extend (TimeoutError is an OSError).
STATUS_FOR: tuple[tuple[type[Exception], int], ...] = (
    (BadRequest, 400),
    (Forbidden, 403),
    (NotFound, 404),
    (Conflict, 409),
    (TooManyRequests, 429),
    (PaymentTimeout, 502),
    (PaymentDeclined, 502),
    (ConnectionError, 502),
    (PoolTimeout, 503),
    (ShippingUnavailable, 503),
    (TimeoutError, 504),
)


def status_for(exc: Exception) -> int:
    for kind, status in STATUS_FOR:
        if isinstance(exc, kind):
            return status
    return 500
