-- Merchandising tags ("waterproof", "gift-idea"), searched alongside product names.
CREATE TABLE product_tags (
    product_id INTEGER NOT NULL REFERENCES products (id),
    tag TEXT NOT NULL,
    PRIMARY KEY (product_id, tag)
);

CREATE INDEX idx_product_tags_tag ON product_tags (tag);
