"""Shop code and migrations may come from a model's patch. These are the in-process limits on them."""

from __future__ import annotations

import sqlite3

import pytest

from faultfinder.sandbox.loader import ForbiddenImport, ShopVersion
from faultfinder.sandbox.platform import Database
from faultfinder.sandbox.sim import Scheduler


def _load(source: str) -> ShopVersion:
    return ShopVersion({"shop/__init__.py": "", "shop/evil.py": source})


@pytest.mark.parametrize("statement", ["import os", "import subprocess", "import socket", "from pathlib import Path"])
def test_shop_code_cannot_import_outside_the_allowlist(statement: str) -> None:
    version = _load(statement + "\n")
    try:
        with pytest.raises(ForbiddenImport):
            version.module("evil")
    finally:
        version.unload()


@pytest.mark.parametrize("call", ["open('x', 'w')", "exec('1')", "eval('1')", "__import__('os')"])
def test_shop_code_has_no_escape_builtins(call: str) -> None:
    version = _load(f"def run():\n    return {call}\n")
    try:
        module = version.module("evil")
        with pytest.raises((NameError, ForbiddenImport)):
            module.run()
    finally:
        version.unload()


def test_allowed_imports_still_work() -> None:
    version = _load("import json\nfrom faultfinder.sandbox.platform import Runtime\nVALUE = json.dumps([1])\n")
    try:
        assert version.module("evil").VALUE == "[1]"
    finally:
        version.unload()


def test_migrations_cannot_attach_files() -> None:
    db = Database(Scheduler())
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        db.conn.executescript("ATTACH DATABASE 'stolen.db' AS x;")
