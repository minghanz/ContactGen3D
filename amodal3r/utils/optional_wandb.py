"""Weights & Biases, opt-in.

By default this resolves to the no-op ``wandb_stub`` so that the demo does not
depend on a W&B install or login. Set ``CONTACTGEN3D_WANDB=1`` to log to the
real ``wandb`` package (it must be installed).

Usage:
    from amodal3r.utils.optional_wandb import wandb
"""
import os

if os.environ.get("CONTACTGEN3D_WANDB", "0").lower() in ("1", "true", "yes"):
    import wandb  # noqa: F401
else:
    from amodal3r.utils import wandb_stub as wandb  # noqa: F401
