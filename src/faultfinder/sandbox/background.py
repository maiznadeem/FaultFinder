"""Ordinary commits for the expert tier: the history before the window and a busy deploy train inside it.

A real team ships many small changes, and most of them are innocent. Each commit here is harmless on
its own and with every other one (tests apply them all together), and each message describes the
change the way its author would, without hinting at any effect on an incident. Some touch the same
code paths as the expert faults on purpose, so that "it touched the slow route" is never enough.
"""

from __future__ import annotations

from faultfinder.sandbox.changes import Edit
from faultfinder.sandbox.fault_kit import FaultCommit

_API_DOC = "HTTP handlers. Each takes the runtime and the request's parameters and returns the response body."

PAST: dict[str, FaultCommit] = {
    "customers_email": FaultCommit(
        "dana",
        "Add an email column to customers for receipts",
        (
            Edit(
                path="shop/migrations/0003_customers_email.sql",
                old="",
                new="-- Receipts go to the address on file once the account service backfills it.\n"
                "ALTER TABLE customers ADD COLUMN email TEXT;\n",
            ),
        ),
    ),
    "payments_docstring": FaultCommit(
        "priya",
        "payments: describe the retry in the module docstring",
        (
            Edit(
                path="shop/payments.py",
                old='"""Client for the payment provider, with a bounded retry."""',
                new='"""Client for the payment provider, with a bounded retry and a short pause between attempts."""',
            ),
        ),
    ),
    "pool_comment": FaultCommit(
        "sam",
        "config: note the database's connection budget",
        (
            Edit(
                path="shop/config.toml",
                old="[db]\n",
                new="[db]\n# Per process. The database accepts 40 connections across all instances.\n",
            ),
        ),
    ),
    "worker_docstring": FaultCommit(
        "marco",
        "worker: say that jobs run one at a time",
        (
            Edit(
                path="shop/worker.py",
                old='"""Background worker: takes jobs from the queue table and runs them."""',
                new='"""Background worker: takes jobs from the queue table and runs them, one at a time."""',
            ),
        ),
    ),
    "api_docstring": FaultCommit(
        "lena",
        "api: module docstring mentions the cache",
        (
            Edit(
                path="shop/api.py",
                old=f'"""{_API_DOC}"""',
                new=f'"""{_API_DOC}\n\nProduct pages are served from an in-process cache when it is fresh.\n"""',
            ),
        ),
    ),
}

NOISE: dict[str, FaultCommit] = {
    "document_cache_ttl": FaultCommit(
        "tom",
        "Document the product cache TTL",
        (
            Edit(
                path="shop/config.toml",
                old="[cache]\n",
                new="[cache]\n# Product pages change rarely; a couple of minutes keeps stock counts fresh enough.\n",
            ),
        ),
    ),
    "receipt_wording": FaultCommit(
        "priya",
        "Friendlier receipt subject line",
        (Edit(path="shop/worker.py", old='f"Receipt for order {', new='f"Thanks for your order! Receipt for order {'),),
    ),
    "orders_docstring": FaultCommit(
        "lena",
        "db: note that recent_orders is newest first",
        (
            Edit(
                path="shop/db.py",
                old="def recent_orders(conn: Connection, customer_id: int, limit: int) -> list[Row]:\n",
                new=(
                    "def recent_orders(conn: Connection, customer_id: int, limit: int) -> list[Row]:\n"
                    '    """The customer\'s latest orders, newest first."""\n'
                ),
            ),
        ),
    ),
    "log_charge_amount": FaultCommit(
        "priya",
        "Log the amount on failed charges",
        (
            Edit(
                path="shop/payments.py",
                old="attempt=attempt, error=str(exc)",
                new="attempt=attempt, amount_cents=amount_cents, error=str(exc)",
            ),
        ),
    ),
    "checkout_item_count": FaultCommit(
        "marco",
        "checkout: log the number of lines with each completed order",
        (
            Edit(
                path="shop/api.py",
                old='rt.log.info("checkout.completed", order_id=order_id, total_cents=total)',
                new='rt.log.info("checkout.completed", order_id=order_id, total_cents=total, lines=len(items))',
            ),
        ),
    ),
    "health_route": FaultCommit(
        "sam",
        "Add a health check route for the load balancer",
        (
            Edit(
                path="shop/routes.py",
                old='    "POST /checkout": api.checkout,\n',
                new='    "POST /checkout": api.checkout,\n    "GET /health": lambda rt: {"status": "ok"},\n',
            ),
        ),
    ),
    "worker_retry_comment": FaultCommit(
        "dana",
        "config: spell out the worker's retry schedule",
        (
            Edit(
                path="shop/config.toml",
                old="[worker]\n",
                new="[worker]\n# A failed job waits 2 s, then 4 s; the third failure dead-letters it.\n",
            ),
        ),
    ),
    "claim_job_docstring": FaultCommit(
        "tom",
        "db: clearer docstring for claim_job",
        (
            Edit(
                path="shop/db.py",
                old='"""Take the oldest job that is due. Returns None when the queue is empty."""',
                new='"""Claim the oldest due job by marking it running. Returns None when nothing is due."""',
            ),
        ),
    ),
    "inventory_decrement_log": FaultCommit(
        "lena",
        "worker: log stock decrements from the warehouse feed",
        (
            Edit(
                path="shop/worker.py",
                old='    delta = int(payload["delta"])\n',
                new='    delta = int(payload["delta"])\n'
                "    if delta < 0:\n"
                '        rt.log.info("inventory.decrement", product_id=payload["product_id"], delta=delta)\n',
            ),
        ),
    ),
    "cart_quantity_check": FaultCommit(
        "marco",
        "checkout: reject non-positive quantities",
        (
            Edit(
                path="shop/api.py",
                old='        raise BadRequest("cart is empty")\n',
                new='        raise BadRequest("cart is empty")\n'
                '    if any(item["quantity"] < 1 for item in items):\n'
                '        raise BadRequest("quantities must be positive")\n',
            ),
        ),
    ),
    "payments_attempt_names": FaultCommit(
        "priya",
        "payments: rename attempts to max_attempts",
        (
            Edit(
                path="shop/payments.py",
                old='    attempts = settings["max_retries"] + 1\n    for attempt in range(1, attempts + 1):\n',
                new='    max_attempts = settings["max_retries"] + 1\n    for attempt in range(1, max_attempts + 1):\n',
            ),
            Edit(path="shop/payments.py", old="if attempt == attempts:", new="if attempt == max_attempts:"),
        ),
    ),
    "products_name_index": FaultCommit(
        "dana",
        "db: index products by name for the admin search",
        (
            Edit(
                path="shop/migrations/0005_products_name_index.sql",
                old="",
                new="-- The admin product search filters by name.\n"
                "CREATE INDEX idx_products_name ON products (name);\n",
            ),
        ),
    ),
    "longer_product_cache": FaultCommit(
        "tom",
        "Cache product pages a little longer",
        (Edit(path="shop/config.toml", old="product_ttl_s = 120", new="product_ttl_s = 180"),),
    ),
    "pool_timeout_headroom": FaultCommit(
        "sam",
        "Give pool waits a little more headroom",
        (Edit(path="shop/config.toml", old="pool_timeout_ms = 250", new="pool_timeout_ms = 300"),),
    ),
    "payments_config_comment": FaultCommit(
        "priya",
        "config: note where the payment timeout comes from",
        (
            Edit(
                path="shop/config.toml",
                old="[payments]\n",
                new="[payments]\n# The provider's p99 is about 900 ms; 1.5 s leaves room for slow cards.\n",
            ),
        ),
    ),
    "status_for_docstring": FaultCommit(
        "tom",
        "routes: docstring for status_for",
        (
            Edit(
                path="shop/routes.py",
                old="def status_for(exc: Exception) -> int:\n",
                new="def status_for(exc: Exception) -> int:\n"
                '    """The HTTP status for an exception a handler raised; anything unexpected is a 500."""\n',
            ),
        ),
    ),
}
