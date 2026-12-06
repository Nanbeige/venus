"""OPD rollout supervision signal implementations.

The loss/objective strategies live in ``venus.opd.strategies``.  Modules in
this package are deliberately limited to collecting rollout-time signals and
attaching them to Slime ``Sample`` objects.
"""

from .common import ensure_opd_aux, signal_config, strategy_config

__all__ = ["ensure_opd_aux", "signal_config", "strategy_config"]
