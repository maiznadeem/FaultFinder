"""Product reviews: the paged list under a product, the rating summary, and posting a review.

Ratings are not aggregated on read. The worker's ``refresh_rating`` job rewrites a product's row in
``product_ratings`` after each new review, and pages read that row (cached for a few minutes).
"""

from __future__ import annotations

from faultfinder.sandbox.platform import BadRequest, Connection, NotFound, Runtime

from . import db, outbox, util
from .errors import Conflict, TooManyRequests

HOUR_MS = 3_600_000


def summary(rt: Runtime, product_id: int) -> dict[str, object]:
    key = f"rating:{product_id}"
    cached = rt.cache.get(key)
    if isinstance(cached, dict):
        return cached
    with rt.pool.connection() as conn:
        rows = conn.execute("SELECT reviews, average FROM product_ratings WHERE product_id = ?", (product_id,))
    result: dict[str, object] = {"reviews": 0, "average": None}
    if rows:
        result = {"reviews": rows[0]["reviews"], "average": round(rows[0]["average"], 1)}
    rt.cache.set(key, result, ttl_s=rt.config["cache"]["rating_ttl_s"])
    return result


def list_reviews(rt: Runtime, product_id: int, page: int = 1) -> dict[str, object]:
    offset, limit = util.page_bounds(page, rt.config["reviews"]["page_size"])
    with rt.pool.connection() as conn:
        if db.product(conn, product_id) is None:
            raise NotFound(f"product {product_id}")
        rows = conn.execute(
            "SELECT id, customer_id, rating, body, helpful, created_ms FROM reviews "
            "WHERE product_id = ? AND status = 'published' ORDER BY id DESC LIMIT ? OFFSET ?",
            (product_id, limit, offset),
        )
    return {
        "product_id": product_id,
        "page": page,
        "rating": summary(rt, product_id),
        "reviews": [dict(row) for row in rows],
    }


def moderation_status(rt: Runtime, body: str) -> str:
    """Reviews that mention money or lawyers go to a person first; the rest are published straight away."""
    held = rt.config["reviews"]["held_words"]
    return "held" if any(word in util.words(body) for word in held) else "published"


def recent_by_customer(conn: Connection, customer_id: int, since_ms: float) -> int:
    rows = conn.execute(
        "SELECT count(*) AS n FROM reviews WHERE customer_id = ? AND created_ms >= ?", (customer_id, int(since_ms))
    )
    return int(rows[0]["n"])


def submit_review(rt: Runtime, customer_id: int, product_id: int, rating: int, body: str) -> dict[str, object]:
    settings = rt.config["reviews"]
    if not 1 <= rating <= 5:
        raise BadRequest("rating must be between 1 and 5")
    body = body.strip()
    if len(body) < settings["min_body_chars"]:
        raise BadRequest(f"a review needs at least {settings['min_body_chars']} characters")
    now = rt.now_ms()
    status = moderation_status(rt, body)
    with rt.pool.connection() as conn:
        if recent_by_customer(conn, customer_id, now - HOUR_MS) >= settings["max_per_hour"]:
            raise TooManyRequests("too many reviews in the last hour")
        mine = conn.execute(
            "SELECT id FROM reviews WHERE product_id = ? AND customer_id = ?", (product_id, customer_id)
        )
        if mine:
            raise Conflict(f"customer {customer_id} already reviewed product {product_id}")
        rows = conn.execute(
            "INSERT INTO reviews (product_id, customer_id, rating, body, status, created_ms) "
            "VALUES (?, ?, ?, ?, ?, ?) RETURNING id",
            (product_id, customer_id, rating, body, status, int(now)),
        )
        review_id = int(rows[0]["id"])
        if status == "published":
            db.enqueue(conn, "refresh_rating", {"product_id": product_id}, now)
            outbox.publish(conn, "review.created", {"review_id": review_id, "product_id": product_id}, now)
    rt.log.info("review.submitted", review_id=review_id, product_id=product_id, status=status)
    return {"review_id": review_id, "status": status}
