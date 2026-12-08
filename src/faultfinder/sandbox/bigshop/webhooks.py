"""Inbound webhooks. The carrier calls us with tracking updates for the parcels we handed it.

The carrier retries anything that is not a 2xx for a day, so an update we cannot match is
acknowledged and logged rather than refused: refusing it would only bring it back.
"""

from __future__ import annotations

from faultfinder.sandbox.platform import BadRequest, Runtime

from . import db, outbox
from .errors import Forbidden

STATUSES = ("label_created", "in_transit", "out_for_delivery", "delivered", "returned")


def signature(tracking_number: str, status: str, secret: str) -> str:
    """The carrier's scheme: a checksum over the fields and our shared secret, as eight hex digits."""
    h = 0
    for ch in f"{tracking_number}|{status}|{secret}":
        h = (h * 131 + ord(ch)) % 4_294_967_291
    return f"{h:08x}"


def carrier_update(rt: Runtime, tracking_number: str, status: str, signature_hex: str) -> dict[str, object]:
    if signature(tracking_number, status, rt.config["webhooks"]["carrier_secret"]) != signature_hex:
        raise Forbidden("bad signature")
    if status not in STATUSES:
        raise BadRequest(f"unknown status {status!r}")
    now = rt.now_ms()
    with rt.pool.connection() as conn:
        rows = conn.execute(
            "UPDATE shipments SET status = ?, updated_ms = ? WHERE tracking_number = ? RETURNING id, order_id",
            (status, int(now), tracking_number),
        )
        if not rows:
            rt.log.warning("webhook.unknown_parcel", tracking_number=tracking_number, status=status)
            return {"ok": True, "matched": False}
        order_id = rows[0]["order_id"]
        if status == "delivered":
            db.enqueue(conn, "send_delivery_notice", {"order_id": order_id}, now)
            outbox.publish(conn, "shipment.delivered", {"order_id": order_id}, now)
    return {"ok": True, "matched": True}
