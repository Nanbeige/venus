import logging
import sys

import wandb

from slime.observability import wandb_utils
from slime.observability.tensorboard_utils import _TensorboardAdapter

_LOGGER_CONFIGURED = False


# ref: SGLang
def configure_logger(prefix: str = ""):
    global _LOGGER_CONFIGURED
    if _LOGGER_CONFIGURED:
        return

    _LOGGER_CONFIGURED = True

    logging.basicConfig(
        level=logging.INFO,
        format=f"[%(asctime)s{prefix}] %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def init_tracking(args, primary: bool = True, **kwargs):
    if primary:
        wandb_utils.init_wandb_primary(args, **kwargs)
    else:
        wandb_utils.init_wandb_secondary(args, **kwargs)
    # Lazily initialize the optional Insight collector only when --use-insight is set,
    # keeping zero import and zero runtime overhead when disabled.
    if getattr(args, "use_insight", False):
        from venus_insight.integrations.slime import init_insight

        init_insight(args, primary=primary, **kwargs)


def finish_tracking(args):
    # Flush and close the Insight collector only if its runtime module was loaded in this process.
    if (insight := sys.modules.get("venus_insight.integrations.slime.runtime")) is not None:
        insight.finish_insight(args)
    if not args.use_wandb:
        return
    try:
        if wandb.run is not None:
            wandb.finish()
    except Exception:
        logging.getLogger(__name__).exception("Failed to finish wandb run")


# TODO further refactor, e.g. put TensorBoard init to the "init" part
def log(args, metrics, step_key: str):
    if args.use_wandb:
        wandb.log(metrics)

    if args.use_tensorboard:
        metrics_except_step = {k: v for k, v in metrics.items() if k != step_key}
        _TensorboardAdapter(args).log(data=metrics_except_step, step=metrics[step_key])

    # Mirror scalar training/rollout metrics to the Insight Parquet collector when enabled.
    if getattr(args, "use_insight", False):
        from venus_insight.integrations.slime import log_metrics

        log_metrics(args, metrics, step_key=step_key)
