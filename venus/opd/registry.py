"""Single strategy factory registry for Venus OPD objectives."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from venus.opd.strategy import OPDStrategy

from .strategies import GOPDStrategy, ManyFacesStrategy, PowerStrategy, TrOPDStrategy, UniStrategy, VanillaStrategy

StrategyFactory = Callable[..., OPDStrategy]

_STRATEGY_FACTORIES: Mapping[str, StrategyFactory] = {
    "gopd": GOPDStrategy,
    "many_faces": ManyFacesStrategy,
    "power": PowerStrategy,
    "tropd": TrOPDStrategy,
    "uni": UniStrategy,
    "vanilla": VanillaStrategy,
}
_OBJECTIVE_ALIASES: Mapping[str, str] = {
    "exopd": "gopd",
}


def create_strategy(
    objective: str,
    *,
    config: Mapping[str, Any] | None = None,
) -> OPDStrategy:
    raw = str(objective).strip().lower().replace("-", "_")
    canonical = _OBJECTIVE_ALIASES.get(raw, raw)
    factory = _STRATEGY_FACTORIES.get(canonical)
    if factory is None:
        supported = ", ".join(sorted(_STRATEGY_FACTORIES))
        raise ValueError(f"unknown Venus OPD objective {objective!r}; supported objectives: {supported}")
    return factory(objective=canonical, config=config or {})


def registered_objectives() -> tuple[str, ...]:
    return tuple(sorted(_STRATEGY_FACTORIES))


__all__ = ["create_strategy", "registered_objectives"]
