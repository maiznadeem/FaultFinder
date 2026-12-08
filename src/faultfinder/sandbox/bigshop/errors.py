"""Errors the handlers raise that the platform does not define. ``routes.STATUS_FOR`` maps them to statuses."""

from __future__ import annotations


class Forbidden(Exception):
    """The caller may not do this (HTTP 403)."""


class Conflict(Exception):
    """The request clashes with the current state, such as a second review of the same product (HTTP 409)."""


class TooManyRequests(Exception):
    """The caller is over a rate limit (HTTP 429)."""


class ShippingUnavailable(Exception):
    """No shipping price could be found for the cart, so it cannot be sold (HTTP 503)."""
