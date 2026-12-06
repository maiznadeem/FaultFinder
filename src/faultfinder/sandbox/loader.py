"""Import one version of the shop's source tree from memory.

Each deploy in a scenario is a full file tree (path -> text). To run a version, its Python
files are compiled under their repository paths (``shop/api.py``), so tracebacks in the
logs point at the same paths and line numbers the agent can read with its code tools.

Shop code may come from a model's proposed fix, so it runs with a short list of allowed
imports and without the builtins that reach outside the process (``open``, ``exec``, ...).
This is one layer, not a sandbox: Python cannot fully contain hostile code in-process, which
is why fix verification also runs in a separate, scrubbed process (see ``faultfinder.verify``).
"""

from __future__ import annotations

import builtins
import importlib.abc
import importlib.machinery
import itertools
import linecache
import sys
import types
from collections.abc import Mapping, Sequence
from typing import Any

_PACKAGE = "shop"
_counter = itertools.count()

ALLOWED_IMPORTS = frozenset(
    {
        "__future__",
        "collections",
        "collections.abc",
        "dataclasses",
        "json",
        "math",
        "typing",
        "faultfinder.sandbox.platform",
    }
)
_BLOCKED_BUILTINS = ("open", "exec", "eval", "compile", "input", "breakpoint", "__import__", "globals", "vars")


class ForbiddenImport(ImportError):
    """Shop code tried to import a module outside the allowed list."""


def _guarded_import(
    name: str,
    globals_: Mapping[str, object] | None = None,
    locals_: Mapping[str, object] | None = None,
    fromlist: Sequence[str] = (),
    level: int = 0,
) -> Any:
    if level == 0 and name not in ALLOWED_IMPORTS:
        raise ForbiddenImport(f"shop code may not import {name!r}")
    return builtins.__import__(name, globals_, locals_, fromlist, level)


_SAFE_BUILTINS: dict[str, object] = {k: v for k, v in vars(builtins).items() if k not in _BLOCKED_BUILTINS} | {
    "__import__": _guarded_import
}


class _SourceLoader(importlib.abc.Loader):
    def __init__(self, path: str, source: str) -> None:
        self.path = path
        self.source = source

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        module.__dict__["__builtins__"] = _SAFE_BUILTINS
        exec(compile(self.source, self.path, "exec"), module.__dict__)


class _TreeFinder(importlib.abc.MetaPathFinder):
    def __init__(self, root: str, files: Mapping[str, str]) -> None:
        self.root = root
        self.files = files

    def find_spec(
        self, fullname: str, path: object = None, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith(self.root + "."):
            return None
        rel = fullname[len(self.root) + 1 :].replace(".", "/")
        file = f"{_PACKAGE}/{rel}.py"
        if file not in self.files:
            return None
        return importlib.machinery.ModuleSpec(fullname, _SourceLoader(file, self.files[file]), origin=file)


class ShopVersion:
    """A loaded shop package. Modules are imported lazily through ``module(name)``."""

    def __init__(self, files: Mapping[str, str]) -> None:
        self.files = dict(files)
        self.package = f"_shop_v{next(_counter)}"
        package = types.ModuleType(self.package)
        package.__path__ = []
        package.__package__ = self.package
        sys.modules[self.package] = package
        self._finder = _TreeFinder(self.package, self.files)
        sys.meta_path.insert(0, self._finder)

    def module(self, name: str) -> types.ModuleType:
        return importlib.import_module(f"{self.package}.{name}")

    def activate_sources(self) -> None:
        """Point ``linecache`` at this version's text so tracebacks quote the right lines."""
        for path, text in self.files.items():
            if path.endswith(".py"):
                lines = text.splitlines(keepends=True)
                linecache.cache[path] = (len(text), None, lines, path)

    def unload(self) -> None:
        for name in [n for n in sys.modules if n == self.package or n.startswith(self.package + ".")]:
            del sys.modules[name]
        if self._finder in sys.meta_path:
            sys.meta_path.remove(self._finder)
