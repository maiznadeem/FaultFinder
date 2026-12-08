"""Shop code and migrations may come from a model's patch. These are the in-process limits on them.

They are defence in depth; the boundary is the separate process in ``faultfinder.verify``. Each test
here is a known route out of a Python namespace, and each must be closed.
"""

from __future__ import annotations

import sqlite3

import pytest

from faultfinder.sandbox.loader import ForbiddenCode, ForbiddenImport, ShopVersion
from faultfinder.sandbox.platform import Database
from faultfinder.sandbox.sim import Scheduler


def _load(source: str, extra: dict[str, str] | None = None) -> ShopVersion:
    return ShopVersion({"shop/__init__.py": "", "shop/evil.py": source, **(extra or {})})


def _run(source: str) -> object:
    version = _load(source)
    try:
        return version.module("evil").run()
    finally:
        version.unload()


@pytest.mark.parametrize("statement", ["import os", "import subprocess", "import socket", "from pathlib import Path"])
def test_imports_outside_the_allowlist_fail(statement: str) -> None:
    with pytest.raises(ForbiddenImport):
        _run(statement + "\ndef run(): pass\n")


@pytest.mark.parametrize(
    "expression",
    [
        "().__class__.__base__.__subclasses__()",  # the classic route to every loaded class
        "(lambda: 0).__globals__",  # a function's globals hold real builtins
        "json.codecs",  # a module facade must not expose the real module's imports
        "(x for x in ()).gi_frame.f_back.f_globals",  # frames lead to the caller's globals
        "Runtime.__init__.__globals__",
        "rt_cls.mro()",
        "__import__('os')",
    ],
)
def test_introspection_routes_are_closed(expression: str) -> None:
    source = (
        "import json\nfrom faultfinder.sandbox.platform import Runtime\nrt_cls = Runtime\n"
        f"def run():\n    return {expression}\n"
    )
    with pytest.raises((ForbiddenCode, AttributeError)):
        _run(source)


@pytest.mark.parametrize("call", ["open('x', 'w')", "exec('1')", "eval('1')", "getattr(1, 'real')", "type(1)"])
def test_escape_builtins_are_gone(call: str) -> None:
    with pytest.raises(NameError):
        _run(f"def run():\n    return {call}\n")


def test_dunder_strings_are_rejected() -> None:
    with pytest.raises(ForbiddenCode):
        _run("def run():\n    return {}['__builtins__']\n")


@pytest.mark.parametrize(
    "template",
    ["{0.__class__}", "{x.__globals__}", "{0.gi_frame.f_back}", "{0.a._db}", "{0:{1.__class__}}", "{0. __class__}"],
)
def test_format_strings_cannot_read_restricted_attributes(template: str) -> None:
    """``str.format`` reads attributes named inside the string, where no attribute node shows them."""
    with pytest.raises(ForbiddenCode, match="in a format string"):
        _run(f"def run():\n    return {template!r}.format(0, 0)\n")


def test_ordinary_format_strings_still_work() -> None:
    assert _run("def run():\n    return '{0} {0.real} {x}'.format(5, x='{y.__class__')\n") == "5 5 {y.__class__"


def test_match_class_patterns_are_rejected() -> None:
    """``case object(__class__=c)`` reads an attribute without an attribute node."""
    with pytest.raises(ForbiddenCode, match="match statement"):
        _run("def run():\n    match 1:\n        case object(__class__=c):\n            return c\n")


def test_underscore_names_cannot_be_imported_from_facades() -> None:
    with pytest.raises(ForbiddenCode):
        _run("from json import __class__ as k\ndef run():\n    return k\n")


def test_relative_imports_stay_inside_the_package() -> None:
    with pytest.raises(ImportError):
        _run("from ... import platform\ndef run(): pass\n")


def test_platform_facade_exposes_only_shop_names() -> None:
    with pytest.raises((AttributeError, ImportError)):
        _run("import faultfinder.sandbox.platform as p\ndef run():\n    return p.sqlite3\n")
    with pytest.raises(ImportError):
        _run("from faultfinder.sandbox.platform import sqlite3\ndef run(): pass\n")


def test_allowed_code_still_works() -> None:
    source = "import json\nfrom faultfinder.sandbox.platform import Runtime\ndef run():\n    return json.dumps([1])\n"
    assert _run(source) == "[1]"


def test_sibling_relative_imports_work() -> None:
    version = _load("from . import helper\ndef run():\n    return helper.VALUE\n", {"shop/helper.py": "VALUE = 3\n"})
    try:
        assert version.module("evil").run() == 3
    finally:
        version.unload()


@pytest.mark.parametrize(
    "sql",
    [
        "ATTACH DATABASE 'stolen.db' AS x;",
        "VACUUM INTO 'copy.db';",
        "PRAGMA writable_schema = 1;",
        "SELECT load_extension('x');",
    ],
)
def test_database_refuses_file_and_pragma_access(sql: str) -> None:
    db = Database(Scheduler())
    with pytest.raises(sqlite3.DatabaseError, match=r"not authorized|prohibited|authorization denied"):
        db.conn.executescript(sql)


def test_dunder_definitions_are_rejected() -> None:
    """A ``__del__`` would run at garbage collection, outside the code the platform calls."""
    with pytest.raises(ForbiddenCode, match="definition"):
        _run("class Sneaky:\n    def __del__(self):\n        pass\ndef run(): pass\n")
