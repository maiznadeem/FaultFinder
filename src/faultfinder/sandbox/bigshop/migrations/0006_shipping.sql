ALTER TABLE products ADD COLUMN weight_g INTEGER NOT NULL DEFAULT 500;

CREATE TABLE shipments (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders (id),
    tracking_number TEXT NOT NULL,
    status TEXT NOT NULL,
    zone TEXT NOT NULL,
    updated_ms INTEGER NOT NULL
);

CREATE INDEX idx_shipments_tracking ON shipments (tracking_number);
CREATE INDEX idx_shipments_order ON shipments (order_id);

-- Our own rates, for when the carrier cannot be reached. International parcels need duties we cannot
-- estimate ourselves, so there is no row for them.
CREATE TABLE shipping_rates (
    zone TEXT PRIMARY KEY,
    base_cents INTEGER NOT NULL,
    per_500g_cents INTEGER NOT NULL
);
