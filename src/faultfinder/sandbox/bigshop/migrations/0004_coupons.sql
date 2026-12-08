CREATE TABLE coupons (
    id INTEGER PRIMARY KEY,
    code TEXT NOT NULL,
    kind TEXT NOT NULL,              -- percent, fixed or free_shipping
    amount INTEGER NOT NULL,         -- percentage points for percent, cents for fixed
    min_total_cents INTEGER NOT NULL DEFAULT 0,
    max_uses INTEGER,                -- NULL: no overall limit
    per_customer INTEGER NOT NULL DEFAULT 1,
    ends_ms INTEGER,
    active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE coupon_redemptions (
    id INTEGER PRIMARY KEY,
    coupon_id INTEGER NOT NULL REFERENCES coupons (id),
    customer_id INTEGER NOT NULL,
    order_id INTEGER NOT NULL,
    created_ms INTEGER NOT NULL
);

CREATE UNIQUE INDEX idx_coupons_code ON coupons (code);
CREATE INDEX idx_redemptions_coupon ON coupon_redemptions (coupon_id, customer_id);
