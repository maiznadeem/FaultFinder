CREATE TABLE wishlist_items (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    price_seen_cents INTEGER NOT NULL,
    added_ms INTEGER NOT NULL
);

CREATE UNIQUE INDEX idx_wishlist_customer_product ON wishlist_items (customer_id, product_id);

-- Share links from the shared-wishlists beta. The page is behind the shared_wishlists flag.
CREATE TABLE wishlist_shares (
    token TEXT PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    created_ms INTEGER NOT NULL
);
