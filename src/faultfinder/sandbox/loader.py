"""Import one version of the shop's source tree from memory, with limits on what it can reach.

Each deploy in a scenario is a full file tree (path -> text). To run a version, its Python files are
compiled under their repository paths (``shop/api.py``), so tracebacks in the logs point at the same
paths and line numbers the agent can read with its code tools.

Shop code may come from a model's proposed fix, so before it runs it must pass four limits:

1. A syntax check rejects access to private or introspection attributes (``x._db``, ``__class__``,
   ``gi_frame``, ``f_globals``, ...), also inside format strings, and dunder string keys, the usual
   routes out of a namespace.
2. Imports are limited to a few modules, and each one is a facade holding only the names the shop
   needs, so ``json.codecs`` or ``typing.sys`` are not there to reach.
3. Builtins that reach outside the process or around the syntax check (``open``, ``exec``,
   ``getattr``, ``type``, ...) are removed.
4. Relative imports resolve only inside this version's own package.

These limits are defence in depth, not a security boundary: in-process Python cannot be made safe
against hostile code. The boundary is ``faultfinder.verify``, which runs proposed fixes in a separate
process (a network-less container when Docker is available) with no secrets in its environment.
"""

from __future__ import annotations

import ast
import builtins
import collections.abc
import dataclasses
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import itertools
import json
import linecache
import math
import re
import string
import sys
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_PACKAGE = "shop"
_counter = itertools.count()
_FIELD_ATTRIBUTE = re.compile(r"\.\s*([^.\[\s]+)")  # each ".name" in a format field such as "0.a[1].b"

_INTROSPECTION_ATTRS = frozenset(
    {
        "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "ag_frame", "ag_code",
        "f_back", "f_globals", "f_locals", "f_builtins", "f_code", "tb_frame", "tb_next", "mro", "gr_frame",
        "gr_context", "gr_parent",
    }
)  # fmt: skip
_REMOVED_BUILTINS = frozenset(
    {
        "open", "exec", "eval", "compile", "input", "breakpoint", "help", "exit", "quit", "globals", "locals",
        "vars", "dir", "getattr", "setattr", "delattr", "type", "object", "super", "memoryview", "classmethod",
        "staticmethod", "property", "print", "__loader__", "__spec__",
    }
)  # fmt: skip


def _facade(name: str, module: types.ModuleType, names: Sequence[str]) -> types.ModuleType:
    facade = types.ModuleType(name)
    for attr in names:
        setattr(facade, attr, getattr(module, attr))
    return facade


def _platform_facade() -> types.ModuleType:
    from faultfinder.sandbox import platform  # noqa: PLC0415  (platform imports this module's users)

    exported = (
        "Connection",
        "Row",
        "Runtime",
        "PoolTimeout",
        "PaymentTimeout",
        "PaymentDeclined",
        "NotFound",
        "BadRequest",
    )
    return _facade("faultfinder.sandbox.platform", platform, exported)


_FACADES: dict[str, Callable[[], types.ModuleType]] = {
    "__future__": lambda: _facade("__future__", __import__("__future__"), ["annotations"]),
    "json": lambda: _facade("json", json, ["dumps", "loads", "JSONDecodeError"]),
    "math": lambda: _facade("math", math, ["ceil", "floor", "inf", "isfinite", "log", "sqrt"]),
    "typing": lambda: _facade("typing", typing, ["Any", "Literal", "TypedDict", "cast"]),
    "collections.abc": lambda: _facade(
        "collections.abc", collections.abc, ["Callable", "Iterable", "Mapping", "Sequence"]
    ),
    "dataclasses": lambda: _facade("dataclasses", dataclasses, ["dataclass", "field"]),
    "faultfinder.sandbox.platform": _platform_facade,
}
ALLOWED_IMPORTS = frozenset(_FACADES)


class ForbiddenImport(ImportError):
    """Shop code tried to import a module outside the allowed list."""


class ForbiddenCode(SyntaxError):
    """Shop code uses a construct the loader does not allow."""


def _restricted(name: str) -> bool:
    return name.startswith("_") or name in _INTROSPECTION_ATTRS


def _format_attribute(text: str) -> str | None:
    """A restricted attribute that ``text`` would read if used as a format string (``"{0.__class__}".format(x)``)."""
    try:
        fields = [(name, spec) for _, name, spec, _ in string.Formatter().parse(text) if name is not None]
    except ValueError:  # not a valid format string, so ``format`` would raise before reading anything
        return None
    for name, spec in fields:
        attributes: list[str] = _FIELD_ATTRIBUTE.findall(name)
        if bad := next((attr for attr in attributes if _restricted(attr)), None):
            return bad
        if spec and (nested := _format_attribute(spec)):  # "{0:{1.__class__}}"
            return nested
    return None


def check_source(path: str, source: str) -> None:
    """Reject private and introspection attribute access before the code is compiled.

    Attribute reads hide in more places than ``x.attr``: ``match`` class patterns read attributes
    by keyword, ``from m import name`` is a ``getattr`` on the module, and a format string's field
    (``"{0.__class__}"``) is one too. Format strings are checked only where they are literals: one built at run time
    (``("{0._" + "_class__}").format(x)``) is not, and can read such attributes. That is defence in depth; the process
    boundary in ``faultfinder.verify`` is the control.
    """
    tree = ast.parse(source, filename=path)
    for node in ast.walk(tree):
        bad: str | None = None
        if isinstance(node, ast.Attribute) and _restricted(node.attr):
            bad = f"attribute {node.attr!r}"
        elif isinstance(node, ast.Name) and node.id.startswith("__"):
            bad = f"name {node.id!r}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("__"):
            bad = f"string {node.value!r}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and (attr := _format_attribute(node.value)):
            bad = f"attribute {attr!r} in a format string"
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and node.name.startswith("__"):
            bad = f"a definition named {node.name!r}"
        elif isinstance(node, ast.Match):
            bad = "a match statement"
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            bad = next((f"import of {a.name!r}" for a in node.names if _restricted(a.name)), None)
        if bad:
            raise ForbiddenCode(f"{path}:{getattr(node, 'lineno', '?')}: shop code may not use {bad}")


def _import_guard(package: str, extra: Mapping[str, Callable[[], types.ModuleType]]) -> Callable[..., Any]:
    """``__import__`` for shop code. ``extra`` adds facades one world allows beyond ``_FACADES``."""
    makers = {**_FACADES, **extra}
    facades: dict[str, types.ModuleType] = {}

    def guarded_import(
        name: str,
        globals_: Mapping[str, object] | None = None,
        locals_: Mapping[str, object] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        if level == 0:
            if name not in makers:
                raise ForbiddenImport(f"shop code may not import {name!r}")
            if name not in facades:
                facades[name] = makers[name]()
            return facades[name]
        target = importlib.util.resolve_name("." * level + name, package)
        if target != package and not target.startswith(package + "."):
            raise ForbiddenImport(f"relative import {name!r} leaves the shop package")
        return builtins.__import__(name, {"__package__": package, "__name__": package}, None, fromlist, level)

    return guarded_import


@functools.lru_cache(maxsize=2048)
def _checked_code(path: str, source: str) -> types.CodeType:
    """``source`` checked (``check_source``) and compiled under ``path``.

    Both depend on nothing but the path and the text, and a scenario's deploys carry most files unchanged (a
    minefield case loads about 370 modules from about 30 distinct files), so each distinct file is checked and
    compiled once per process. A file that fails the check raises again on every load: exceptions are not cached.
    A code object is immutable, and each load still runs it in a fresh module namespace.
    """
    check_source(path, source)
    return compile(source, path, "exec")


class _SourceLoader(importlib.abc.Loader):
    def __init__(self, path: str, source: str, safe_builtins: dict[str, object]) -> None:
        self.path = path
        self.source = source
        self.safe_builtins = safe_builtins

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        code = _checked_code(self.path, self.source)
        namespace = module.__dict__
        for key in ("__loader__", "__spec__", "__file__", "__cached__"):
            namespace.pop(key, None)
        namespace["__builtins__"] = self.safe_builtins
        exec(code, namespace)


class _TreeFinder(importlib.abc.MetaPathFinder):
    def __init__(self, root: str, files: Mapping[str, str], safe_builtins: dict[str, object]) -> None:
        self.root = root
        self.files = files
        self.safe_builtins = safe_builtins

    def find_spec(
        self, fullname: str, path: object = None, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith(self.root + "."):
            return None
        rel = fullname[len(self.root) + 1 :].replace(".", "/")
        file = f"{_PACKAGE}/{rel}.py"
        if file not in self.files:
            return None
        loader = _SourceLoader(file, self.files[file], self.safe_builtins)
        return importlib.machinery.ModuleSpec(fullname, loader, origin=file)


class ShopVersion:
    """A loaded shop package. Modules are imported lazily through ``module(name)``.

    ``facades`` adds importable modules beyond the usual list, for a world that offers them
    (``WorldSpec.thread_pools``).
    """

    def __init__(
        self, files: Mapping[str, str], facades: Mapping[str, Callable[[], types.ModuleType]] | None = None
    ) -> None:
        self.files = dict(files)
        self.package = f"_shop_v{next(_counter)}"
        safe_builtins = {k: v for k, v in vars(builtins).items() if k not in _REMOVED_BUILTINS}
        safe_builtins["__import__"] = _import_guard(self.package, facades or {})
        package = types.ModuleType(self.package)
        package.__path__ = []
        package.__package__ = self.package
        sys.modules[self.package] = package
        self._finder = _TreeFinder(self.package, self.files, safe_builtins)
        sys.meta_path.insert(0, self._finder)
        self._loaded: dict[str, types.ModuleType] = {}

    def module(self, name: str) -> types.ModuleType:
        """The module, imported on first use. The platform asks on every request, so a module that imported is
        kept here rather than looked up through the import system each time; one that failed is tried again."""
        loaded = self._loaded.get(name)
        if loaded is None:
            loaded = self._loaded[name] = importlib.import_module(f"{self.package}.{name}")
        return loaded

    def activate_sources(self) -> None:
        """Point ``linecache`` at this version's text so tracebacks quote the right lines."""
        for path, text in self.files.items():
            if path.endswith(".py"):
                lines = text.splitlines(keepends=True)
                linecache.cache[path] = (len(text), None, lines, path)

    def unload(self) -> None:
        self._loaded.clear()
        for name in [n for n in sys.modules if n == self.package or n.startswith(self.package + ".")]:
            del sys.modules[name]
        if self._finder in sys.meta_path:
            sys.meta_path.remove(self._finder)
