-- Partners that receive our events, and the topics each one subscribed to (comma separated).
CREATE TABLE partners (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    topics TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);

-- Events are written here in the same transaction as the change they describe, and the exports worker
-- delivers them afterwards, so a partner that is down never fails a checkout.
CREATE TABLE outbox (
    id INTEGER PRIMARY KEY,
    partner TEXT NOT NULL,
    topic TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_ms INTEGER NOT NULL,
    created_ms INTEGER NOT NULL
);

CREATE INDEX idx_outbox_pending ON outbox (status, next_attempt_ms);
