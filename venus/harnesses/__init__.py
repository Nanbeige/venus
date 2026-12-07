"""Venus-maintained Slime BaseHarness implementations."""

from importlib import import_module
from typing import Any

from venus.harness.catalog import HARNESS_SPECS

_EXPORTS = {spec.export_name: spec.harness for spec in HARNESS_SPECS.values()}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        path = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    module_name, symbol_name = path.split(":", 1)
    value = getattr(import_module(module_name), symbol_name)
    globals()[name] = value
    return value
