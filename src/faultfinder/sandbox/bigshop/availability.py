"""Where a product is in stock and how soon it can ship, for the delivery estimate on the product page.

products.stock is the total across warehouses and is what the warehouse feed updates. The split per
warehouse lives in warehouse_stock and is only read here.
"""

from __future__ import annotations

from faultfinder.sandbox.platform import NotFound, Runtime

LOW_STOCK = 5
REGION_FOR_ZONE = {"domestic": "home", "eu": "eu", "international": "home"}


def availability(rt: Runtime, product_id: int, zone: str = "domestic") -> dict[str, object]:
    key = f"availability:{product_id}:{zone}"
    cached = rt.cache.get(key)
    if isinstance(cached, dict):
        return cached
    with rt.pool.connection() as conn:
        rows = conn.execute(
            "SELECT w.code, w.region, w.ships_within_days, s.on_hand - s.reserved AS free "
            "FROM warehouse_stock s JOIN warehouses w ON w.id = s.warehouse_id "
            "WHERE s.product_id = ? ORDER BY w.ships_within_days",
            (product_id,),
        )
    if not rows:
        raise NotFound(f"no stock records for product {product_id}")
    region = REGION_FOR_ZONE.get(zone, "home")
    usable = [row for row in rows if row["free"] > 0]
    local = [row for row in usable if row["region"] == region]
    best = (local or usable)[0] if usable else None
    result: dict[str, object] = {
        "product_id": product_id,
        "in_stock": bool(usable),
        "low_stock": 0 < sum(row["free"] for row in usable) <= LOW_STOCK,
        "ships_within_days": best["ships_within_days"] if best is not None else None,
        "ships_from": best["code"] if best is not None else None,
    }
    rt.cache.set(key, result, ttl_s=60)
    return result
