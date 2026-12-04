"""
Base class for gradient computation.

This is the main governing class for guidance computation.
"""
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any
from dataclasses import replace
import torch

from ..losses.base import GuidanceLoss
from ..core.data_structures import GuidanceIntermediates, GuidanceInputs, GuidanceContext


class GradientComputer(ABC):
    """Base class for computing guidance velocity from gradients.

    This is the main governing class for guidance computation.

    High-level structure:
    1. Outer loop: Recurrent iterations (implemented in base class)
       - Repeatedly apply guidance to update xt
    2. Inner computation: Get g_xt for single step (implemented by subclasses)
       - X0Gradient: May have inner multigrad loop on x0
       - XtGradient: Direct computation from xt
    3. Return: g_xt to be combined with v in flow_euler.py (v_total = v + g_xt)

    IMPORTANT: Returns only the guidance velocity component (g), NOT the total velocity (v+g).
    The predicted velocity (v) is handled separately in flow_euler.py.
    """

    def __init__(self, sigma_min: float = 0.0, inference_model: Any = None):
        """
        Args:
            sigma_min: Minimum noise scale in flow matching
            inference_model: Inference model for gradient computation. Can be either:
                           - A function with signature (model, x_t, t, cond, **kwargs) -> v
                           - A sampler object with _inference_model method (for runtime behavior injection)
        """
        self.sigma_min = sigma_min
        self.inference_model = inference_model

    def compute_guidance_velocity(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,  # GuidanceConfig
        loss_strategy: GuidanceLoss,
        **model_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, GuidanceIntermediates]:
        """Compute the guidance velocity component (g).

        This method handles the outer recurrent loop. Subclasses implement
        _compute_single_guidance_step() for the inner computation.

        Args:
            context: Runtime context with x_t, t, t_prev, model, decoder, etc.
            inputs: Guidance inputs (target_points, target_directions)
            config: GuidanceConfig
            loss_strategy: GuidanceLoss instance for computing loss
            **model_kwargs: Additional parameters for model inference

        Returns:
            g_xt: Guidance velocity component (g) in velocity space [B, C, D, H, W]
            v_pred: Predicted velocity from model (to avoid duplicate inference)
            intermediates: GuidanceIntermediates with x_0_pred, loss, loss_dict, error_dict
        """
        # Check if guidance should be skipped (no target points)
        if inputs.target_points is None:
            # No guidance - just return zero gradient and standard model prediction
            v_pred = self._inference_model(
                context.model, context.x_t, context.t, context.cond,
                enable_grad=False, **model_kwargs
            )
            x_0_pred = self._v_to_x0(
                context.x_t,
                float(context.t.item() if isinstance(context.t, torch.Tensor) else context.t),
                v_pred
            )

            # Return zero guidance
            g_xt = torch.zeros_like(context.x_t)
            intermediates = GuidanceIntermediates(
                x_0_pred=x_0_pred,
                total_loss=torch.tensor(0.0, device=context.x_t.device),
                loss_dict={},
                error_dict={},
                extras={}
            )
            return g_xt, v_pred, intermediates

        num_recurrent = config.num_recurrent

        # Ensure t and t_prev are scalars
        if isinstance(context.t, torch.Tensor):
            t_scalar = context.t.item() if context.t.numel() == 1 else context.t[0].item()
        else:
            t_scalar = float(context.t)

        if isinstance(context.t_prev, torch.Tensor):
            t_prev_scalar = context.t_prev.item() if context.t_prev.numel() == 1 else context.t_prev[0].item()
        else:
            t_prev_scalar = float(context.t_prev)

        # Compute actual dt from timesteps
        # Each recurrent iteration uses the SAME dt (not divided)
        dt = t_scalar - t_prev_scalar

        if num_recurrent == 1:
            # Single step - no recurrent loop
            # Compute guidance and get v_pred from this step
            g_xt, v_pred, intermediates = self._compute_single_guidance_step(
                context, inputs, config, loss_strategy, **model_kwargs
            )
            return g_xt, v_pred, intermediates

        # Recurrent loop: Apply guidance multiple times to update xt

        # Track xt through iterations
        x_t_current = context.x_t.clone()
        x_t_initial = context.x_t.clone()

        # Track cumulative loss
        total_loss = 0.0
        loss_dict_accumulated = {}
        v_pred_final = None  # Will store final velocity prediction
        intermediates_first = None  # Store intermediates from first iteration (has x_0_pred)

        # Outer loop: Apply guidance multiple times to update xt
        # Each iteration uses the SAME dt (not dt/num_recurrent)
        for iter_idx in range(num_recurrent):
            # Create updated context with current x_t and recurrent iteration info
            context_iter = replace(context, x_t=x_t_current, recurrent_iter=iter_idx)

            # Compute guidance velocity for current xt
            # Each iteration gets a fresh v_pred based on updated x_t_current
            g_xt_iter, v_pred_iter, intermediates = self._compute_single_guidance_step(
                context_iter, inputs, config, loss_strategy, **model_kwargs
            )

            # Store intermediates from first iteration (contains x_0_pred before guidance)
            if iter_idx == 0:
                intermediates_first = intermediates

            # Store the final velocity prediction from last iteration
            v_pred_final = v_pred_iter

            # Update xt using guidance velocity
            # Each step uses the SAME dt (not divided by num_recurrent)
            x_t_current = x_t_current - dt * g_xt_iter

            # Accumulate loss
            total_loss += intermediates.total_loss.item()

            # Accumulate loss dict
            for key, value in intermediates.loss_dict.items():
                if key not in loss_dict_accumulated:
                    loss_dict_accumulated[key] = 0.0
                if isinstance(value, torch.Tensor):
                    loss_dict_accumulated[key] += value.item()
                else:
                    loss_dict_accumulated[key] += value

        # Average accumulated losses
        total_loss /= num_recurrent
        for key in loss_dict_accumulated:
            loss_dict_accumulated[key] /= num_recurrent

        # Convert total xt change to final guidance velocity
        # IMPORTANT: Divide by single dt (not total_dt = num_recurrent * dt)
        # We want guidance velocity at CURRENT timestep, not averaged
        total_delta_xt = x_t_current - x_t_initial
        g_xt_final = total_delta_xt / (-dt)  # CORRECT: single dt!

        loss_dict_accumulated['num_recurrent_iters'] = num_recurrent
        loss_dict_accumulated['recurrent_dt'] = dt

        # Create final intermediates using x_0_pred from first iteration
        final_intermediates = GuidanceIntermediates(
            x_0_pred=intermediates.x_0_pred,  # From FIRST iteration (unguided) (changed to last iteration)
            total_loss=torch.tensor(total_loss, device=context.x_t.device),
            loss_dict=loss_dict_accumulated,
            error_dict=intermediates.error_dict,
            extras=intermediates.extras
        )

        return (
            g_xt_final.detach(),
            v_pred_final.detach(),  # Return FINAL v_pred from last iteration
            final_intermediates
        )

    @abstractmethod
    def _compute_single_guidance_step(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        loss_strategy: GuidanceLoss,
        **model_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, GuidanceIntermediates]:
        """Compute g_xt for a single guidance step.

        Each call should run model inference to get fresh v_pred based on current x_t.

        Subclasses implement this differently:
        - X0Gradient: x_t -> v_pred -> x0 -> loss -> grad -> guided_x0 -> g_xt (with optional multigrad)
        - XtGradient: x_t -> v_pred -> x0 -> loss -> grad -> g_xt (direct)

        Args:
            context: Runtime context with x_t, t, t_prev, model, decoder, etc.
            inputs: Guidance inputs (target_points, target_directions)
            config: GuidanceConfig
            loss_strategy: GuidanceLoss instance
            **model_kwargs: Additional parameters for model inference

        Returns:
            g_xt: Guidance velocity for this step [B, C, D, H, W]
            v_pred: Predicted velocity from model (to avoid re-inference externally)
            intermediates: GuidanceIntermediates with x_0_pred, loss, loss_dict, error_dict
        """
        pass

    @abstractmethod
    def get_gradient_mode(self) -> str:
        """Return the gradient mode ('x0' or 'xt')."""
        pass

    def _inference_model(self, model, x_t, t, cond, enable_grad=False, **kwargs):
        """Run model inference to get velocity prediction.

        Args:
            model: DiT model
            x_t: Current state
            t: Timestep
            cond: Conditioning
            **kwargs: Additional model parameters

        Returns:
            v: Predicted velocity
        """
        # # Handle different model interfaces
        # if hasattr(model, 'forward_with_cfg'):
        #     # Classifier-free guidance model
        #     v = model.forward_with_cfg(x_t, t, cond, **kwargs)
        # else:
        #     # Standard model
        #     v = model(x_t, t, cond, **kwargs)

        # return v
        if self.inference_model is not None:
            # Handle both function references and sampler references
            if hasattr(self.inference_model, '_inference_model'):
                # It's a sampler object, call its current _inference_model method
                return self.inference_model._inference_model(model, x_t, t, cond, enable_grad=enable_grad, **kwargs)
            else:
                # # It's a function reference, call it directly
                # return self.inference_model(model, x_t, t, cond, enable_grad=enable_grad, **kwargs)
                raise ValueError("inference_model should be a sampler object with _inference_model method.")
            
        # t_tensor = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
        
        # # VRAM optimization for gradient-enabled inference (needed for xt-based guidance)
        # if enable_grad and x_t.requires_grad:
        #     # Memory optimization: Clear cache and minimize memory footprint
        #     torch.cuda.empty_cache()
            
        #     # Force garbage collection
        #     import gc
        #     gc.collect()
            
        #     # Use mixed precision to save VRAM - use newer API
        #     with torch.amp.autocast('cuda', enabled=True, dtype=torch.float16):
        #         # Enable gradient checkpointing for all model layers if possible
        #         if hasattr(model, 'gradient_checkpointing_enable'):
        #             model.gradient_checkpointing_enable()
                
        #         # Use checkpoint for the entire forward pass
        #         if hasattr(torch.utils.checkpoint, 'checkpoint'):
        #             # Create a wrapper function for checkpointing
        #             def checkpoint_fn(x, t_val, c):
        #                 return model(x, t_val, c, **kwargs)
                    
        #             result = torch.utils.checkpoint.checkpoint(
        #                 checkpoint_fn, x_t, t_tensor, cond,
        #                 use_reentrant=False,  # More memory efficient
        #                 preserve_rng_state=False  # Save memory
        #             )
        #         else:
        #             result = model(x_t, t_tensor, cond, **kwargs)
                
        #         # Restore gradient checkpointing state
        #         if hasattr(model, 'gradient_checkpointing_disable'):
        #             model.gradient_checkpointing_disable()
                
        #         return result
        # else:
        #     # Standard inference without gradient optimization
        #     return model(x_t, t_tensor, cond, **kwargs)
