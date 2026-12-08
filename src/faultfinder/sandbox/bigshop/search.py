"""Product search over names and merchandising tags, with a few sort orders.

The catalogue is a few hundred products, so a LIKE over names is fine and keeps us off a search
cluster. If the catalogue grows past a few thousand, this is the first thing to move.
"""

from __future__ import annotations

from collections.abc import Sequence

from faultfinder.sandbox.platform import BadRequest, Connection, Row, Runtime

from . import util

SORTS = {
    "relevance": "matches DESC, p.id",
    "price_asc": "p.price_cents ASC, p.id",
    "newest": "p.id DESC",
    "rating": "coalesce(r.average, 0) DESC, p.id",
}


def search(rt: Runtime, q: str, page: int = 1, sort: str = "relevance") -> dict[str, object]:
    settings = rt.config["search"]
    terms = util.words(q)[: settings["max_terms"]]
    if not terms:
        raise BadRequest("search needs at least one word")
    if sort not in SORTS:
        raise BadRequest(f"unknown sort {sort!r}; use one of {', '.join(SORTS)}")
    offset, limit = util.page_bounds(page, settings["page_size"])
    with rt.pool.connection() as conn:
        rows = find(conn, terms, sort, limit, offset)
        tags = tags_for(conn, [row["id"] for row in rows])
    results = [
        {
            "id": row["id"],
            "name": row["name"],
            "price_cents": row["price_cents"],
            "rating": row["average"],
            "tags": tags.get(row["id"], []),
        }
        for row in rows
    ]
    return {"q": q, "page": page, "sort": sort, "results": results}


def find(conn: Connection, terms: Sequence[str], sort: str, limit: int, offset: int) -> list[Row]:
    """Products matching any term, by name or by tag; ``matches`` counts how many terms each one matched."""
    match = " + ".join(
        "(lower(p.name) LIKE ? OR EXISTS (SELECT 1 FROM product_tags t WHERE t.product_id = p.id AND t.tag = ?))"
        for _ in terms
    )
    params: list[object] = []
    for term in terms:
        params += [f"%{term}%", term]
    return conn.execute(
        f"SELECT p.id, p.name, p.price_cents, r.average, ({match}) AS matches "
        "FROM products p LEFT JOIN product_ratings r ON r.product_id = p.id "
        f"WHERE matches > 0 ORDER BY {SORTS[sort]} LIMIT ? OFFSET ?",
        (*params, limit, offset),
    )


def tags_for(conn: Connection, product_ids: Sequence[int]) -> dict[int, list[str]]:
    if not product_ids:
        return {}
    marks = ",".join("?" * len(product_ids))
    rows = conn.execute(
        f"SELECT product_id, tag FROM product_tags WHERE product_id IN ({marks}) ORDER BY tag", tuple(product_ids)
    )
    out: dict[int, list[str]] = {}
    for row in rows:
        out.setdefault(row["product_id"], []).append(row["tag"])
    return out
