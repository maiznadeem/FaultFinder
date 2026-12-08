CREATE TABLE gift_cards (
    code TEXT PRIMARY KEY,
    balance_cents INTEGER NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    expires_ms INTEGER,
    frozen INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE gift_card_ledger (
    id INTEGER PRIMARY KEY,
    code TEXT NOT NULL REFERENCES gift_cards (code),
    delta_cents INTEGER NOT NULL,
    order_id INTEGER,
    created_ms INTEGER NOT NULL
);

CREATE INDEX idx_gift_card_ledger_code ON gift_card_ledger (code, id);

-- Loyalty points: an append-only ledger. A balance is the sum of a customer's rows.
CREATE TABLE loyalty_points (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    points INTEGER NOT NULL,
    reason TEXT NOT NULL,
    order_id INTEGER,
    created_ms INTEGER NOT NULL
);

CREATE INDEX idx_loyalty_customer ON loyalty_points (customer_id, created_ms);

CREATE TABLE email_preferences (
    customer_id INTEGER PRIMARY KEY,
    marketing INTEGER NOT NULL DEFAULT 0,
    order_updates INTEGER NOT NULL DEFAULT 1,
    price_drops INTEGER NOT NULL DEFAULT 1,
    updated_ms INTEGER NOT NULL
);

-- "Customers also bought": rebuilt from recent orders by the worker's refresh_related job.
CREATE TABLE related_products (
    product_id INTEGER NOT NULL,
    related_id INTEGER NOT NULL,
    score REAL NOT NULL,
    PRIMARY KEY (product_id, related_id)
);
