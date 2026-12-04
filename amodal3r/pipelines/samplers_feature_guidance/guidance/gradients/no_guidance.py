"""
No-guidance gradient computer.

Returns zero guidance velocity, only computes model prediction.
Useful for:
1. Unguided sampling
2. Visualization comparison (both guided/unguided go through same interface)
"""
from typing import Tuple, Dict, Any
import torch

from .base import GradientComputer
from ..losses.base import GuidanceLoss
from ..core.data_structures import GuidanceIntermediates, GuidanceContext, GuidanceInputs


class NoGuidance(GradientComputer):
    """No-guidance gradient computer.

    Returns zero guidance velocity (g_xt = 0), only computes v_pred.
    Allows unguided and guided sampling to use the same interface.
    """

    def __init__(self, sigma_min: float = 0.0, inference_model: Any = None):
        """
        Args:
            sigma_min: Minimum noise scale (same as other gradient computers)
            inference_model: Inference model for gradient computation
        """
        super().__init__(sigma_min, inference_model=inference_model)

    def get_gradient_mode(self) -> str:
        return 'none'

    def _compute_single_guidance_step(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        loss_strategy: GuidanceLoss,
        **model_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, GuidanceIntermediates]:
        """Compute zero guidance, only v_pred.

        Args:
            context: Runtime context with x_t, t, model, cond, etc.
            inputs: Guidance inputs (not used for no-guidance)
            config: GuidanceConfig (not used)
            loss_strategy: GuidanceLoss instance (not used)
            **model_kwargs: Additional parameters for model inference

        Returns:
            g_xt: Zero guidance velocity [B, C, D, H, W]
            v_pred: Predicted velocity from model
            intermediates: GuidanceIntermediates with x_0_pred, zero loss
        """
        t_scalar = context.t.item() if isinstance(context.t, torch.Tensor) and context.t.numel() == 1 else float(context.t)

        # Get model prediction (no gradients needed)
        with torch.no_grad():
            v_pred = self._inference_model(context.model, context.x_t, context.t, context.cond, **model_kwargs)

        # Compute x_0_pred from v_pred (unguided prediction)
        x_0_pred = self._v_to_x0(context.x_t, t_scalar, v_pred)

        # Zero guidance
        g_xt = torch.zeros_like(context.x_t)

        # Create intermediates
        intermediates = GuidanceIntermediates(
            x_0_pred=x_0_pred.detach(),
            total_loss=torch.tensor(0.0, device=context.x_t.device),
            loss_dict={}
        )

        return g_xt, v_pred, intermediates

    def _v_to_x0(self, x_t: torch.Tensor, t: float, v: torch.Tensor) -> torch.Tensor:
        """Convert velocity to x0 prediction."""
        return (1 - self.sigma_min) * x_t - (self.sigma_min + (1 - self.sigma_min) * t) * v
