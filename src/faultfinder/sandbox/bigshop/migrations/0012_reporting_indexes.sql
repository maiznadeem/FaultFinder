-- The daily report reads one day of orders at a time; without this it scanned every order twice a minute.
CREATE INDEX idx_orders_created ON orders (created_ms);
