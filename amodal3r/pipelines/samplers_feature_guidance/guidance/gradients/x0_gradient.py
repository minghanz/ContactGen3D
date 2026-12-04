"""
X0-based gradient computation.

Computes gradients w.r.t. the clean output x0, then converts to guidance velocity.
Supports inner multigrad loop for iterative x0 refinement.
"""
from typing import Tuple, Dict, Any
import torch

from .base import GradientComputer
from ..losses.base import GuidanceLoss
from ..core.data_structures import GuidanceIntermediates, GuidanceContext, GuidanceInputs


class X0Gradient(GradientComputer):
    """Compute guidance velocity from x0-based gradients.

    Process for single step:
    1. Predict x0 from current xt
    2. Inner loop (multigrad): Iteratively refine x0
       - Enable gradients on x0
       - Compute loss on x0
       - Get gradient: dx0/dloss
       - Update x0: x0 = x0 - strength * grad
    3. Convert total x0 change to g_xt

    The outer recurrent loop is handled in the base class.

    Returns only the guidance velocity component (g), not the total velocity.
    """

    def __init__(self, sigma_min: float = 0.0, inference_model: Any = None):
        """
        Args:
            sigma_min: Minimum noise scale in flow matching
            inference_model: Inference model for gradient computation
        """
        super().__init__(sigma_min, inference_model=inference_model)

    def get_gradient_mode(self) -> str:
        return 'x0'

    def _compute_single_guidance_step(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        loss_strategy: GuidanceLoss,
        **model_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, GuidanceIntermediates]:
        """Compute g_xt for a single guidance step.

        This implements x0-based guidance with optional inner multigrad loop.

        Args:
            context: Runtime context with x_t, t, model, decoder, etc.
            inputs: Guidance inputs (target_points, target_directions)
            config: GuidanceConfig
            loss_strategy: GuidanceLoss instance
            **model_kwargs: Additional parameters for model inference

        Returns:
            g_xt: Guidance velocity for this step [B, C, D, H, W]
            v_pred: Predicted velocity from model
            intermediates: GuidanceIntermediates with x_0_pred, loss, loss_dict
        """
        num_multigrad = config.num_multigrad

        # Ensure t is scalar
        if isinstance(context.t, torch.Tensor):
            t_scalar = context.t.item() if context.t.numel() == 1 else context.t[0].item()
        else:
            t_scalar = float(context.t)

        # Step 1: Get model prediction for current x_t
        v_pred = self._inference_model(context.model, context.x_t, context.t, context.cond, **model_kwargs)

        # Step 2: Get initial x0 prediction from v_pred (BEFORE guidance)
        with torch.no_grad():
            x_0_pred = self._v_to_x0(context.x_t, t_scalar, v_pred)  # This is the unguided x_0
            x_0_current = x_0_pred.clone()
            x_0_initial = x_0_current.clone()

        # Track cumulative loss
        total_loss = 0.0
        loss_dict_accumulated = {}
        source_info_first = None  # Store source_info from first iteration

        # Step 2: Inner loop - iteratively refine x0 (multigrad)
        for iter_idx in range(num_multigrad):
            # Enable gradients on current x0
            x_0_current.requires_grad_(True)

            with torch.enable_grad():
                # Decode x0 to voxel grid
                voxel_grid = context.decoder(x_0_current)

                # Compute loss with new structured parameters
                loss_computation = loss_strategy.compute_loss(
                    x_0=x_0_current,
                    voxel_grid=voxel_grid,
                    context=context,
                    inputs=inputs,
                    config=config,
                    **model_kwargs
                )

                loss = loss_computation.loss
                loss_dict = loss_computation.loss_dict

                # Store source_info from first iteration (contains visualization dict)
                if iter_idx == 0:
                    source_info_first = loss_computation.source_info

                # Compute gradient
                grad_x0 = torch.autograd.grad(
                    outputs=loss,
                    inputs=x_0_current,
                    create_graph=False
                )[0]
                print(f"Iter {iter_idx+1}/{num_multigrad}, Loss: {loss.item():.4f}, Grad Norm: {grad_x0.norm().item():.4f}")

            # Update x0
            with torch.no_grad():
                x_0_current = x_0_current - config.guidance_strength * grad_x0

            # Accumulate loss
            total_loss += loss.item()

            # Accumulate loss dict (average later)
            for key, value in loss_dict.items():
                if key not in loss_dict_accumulated:
                    loss_dict_accumulated[key] = 0.0
                if isinstance(value, torch.Tensor):
                    loss_dict_accumulated[key] += value.item()
                else:
                    loss_dict_accumulated[key] += value

        # Average accumulated losses
        total_loss /= num_multigrad
        for key in loss_dict_accumulated:
            loss_dict_accumulated[key] /= num_multigrad

        # Step 3: Convert total x0 change to guidance velocity
        # delta_x0 = x_0_final - x_0_initial
        # g_xt = -delta_x0 / (sigma_min + (1-sigma_min)*t)
        delta_x0 = x_0_current - x_0_initial
        g_xt = -delta_x0 / (self.sigma_min + (1 - self.sigma_min) * t_scalar)

        if num_multigrad > 1:
            loss_dict_accumulated['num_multigrad_iters'] = num_multigrad

        # Create intermediates
        intermediates = GuidanceIntermediates(
            x_0_pred=x_0_pred.detach(),  # Unguided x_0 prediction
            total_loss=torch.tensor(total_loss, device=context.x_t.device),
            loss_dict=loss_dict_accumulated,
            extras={'source_info': source_info_first}  # Visualization data from first iteration
        )

        return (
            g_xt.detach(),
            v_pred.detach(),  # Return v_pred to avoid re-inference externally
            intermediates
        )

    def _v_to_x0(self, x_t: torch.Tensor, t: float, v: torch.Tensor) -> torch.Tensor:
        """Convert velocity prediction to x0.

        Formula: x_0 = (1 - sigma_min) * x_t - (sigma_min + (1 - sigma_min) * t) * v

        Args:
            x_t: Current state [B, C, D, H, W]
            t: Timestep (scalar)
            v: Predicted velocity [B, C, D, H, W]

        Returns:
            x_0: Predicted clean output [B, C, D, H, W]
        """
        return (1 - self.sigma_min) * x_t - (self.sigma_min + (1 - self.sigma_min) * t) * v
