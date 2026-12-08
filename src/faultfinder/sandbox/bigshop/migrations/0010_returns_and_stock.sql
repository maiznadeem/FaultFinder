-- Returns: one row per order line sent back. The refund is issued by the worker once the parcel is in.
CREATE TABLE returns (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders (id),
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'requested',
    refund_cents INTEGER NOT NULL,
    created_ms INTEGER NOT NULL
);

CREATE INDEX idx_returns_order ON returns (order_id);

-- Stock per warehouse. products.stock stays the sum, for the pages that only need "in stock or not".
CREATE TABLE warehouses (
    id INTEGER PRIMARY KEY,
    code TEXT NOT NULL,
    region TEXT NOT NULL,
    ships_within_days INTEGER NOT NULL
);

CREATE TABLE warehouse_stock (
    warehouse_id INTEGER NOT NULL REFERENCES warehouses (id),
    product_id INTEGER NOT NULL REFERENCES products (id),
    on_hand INTEGER NOT NULL,
    reserved INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (product_id, warehouse_id)
);
