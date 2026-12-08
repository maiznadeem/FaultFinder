-- Product reviews. Published reviews count toward a product's rating; held ones wait for a moderator.
CREATE TABLE reviews (
    id INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL REFERENCES products (id),
    customer_id INTEGER NOT NULL REFERENCES customers (id),
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    body TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'published',
    helpful INTEGER NOT NULL DEFAULT 0,
    created_ms INTEGER NOT NULL
);

-- One row per product, refreshed by the worker after each new review, so pages never aggregate reviews.
CREATE TABLE product_ratings (
    product_id INTEGER PRIMARY KEY,
    reviews INTEGER NOT NULL,
    average REAL NOT NULL,
    updated_ms INTEGER NOT NULL
);

CREATE INDEX idx_reviews_product ON reviews (product_id, status, id);
CREATE INDEX idx_reviews_customer ON reviews (customer_id, created_ms);
