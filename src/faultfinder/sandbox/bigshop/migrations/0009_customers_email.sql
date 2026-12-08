-- Receipts and delivery notices go to the address on file once the account service backfills it.
ALTER TABLE customers ADD COLUMN email TEXT;
