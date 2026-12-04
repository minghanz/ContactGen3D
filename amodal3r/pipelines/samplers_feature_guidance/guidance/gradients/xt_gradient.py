"""
Xt-based gradient computation.

Computes gradients directly w.r.t. the noisy state xt.
Includes multiple methods: xt_direct, xt_principled, xt_lgd, xt_sampling, xt_sampling_jacobian.
"""
from typing import Tuple, Dict, Any
from dataclasses import replace
import torch
import numpy as np

from .base import GradientComputer
from ..losses.base import GuidanceLoss
from ..core.data_structures import GuidanceIntermediates, GuidanceContext, GuidanceInputs


class XtGradient(GradientComputer):
    """Compute guidance velocity from xt-based gradients.

    Supports multiple methods for computing the guidance velocity directly from xt.
    The outer recurrent loop is handled in the base class.
    """

    def __init__(
        self,
        method: str = 'xt_direct',
        sigma_min: float = 0.0,
        num_samples: int = 10,
        max_lambda: float = 100.0,
        jacobian_reg: float = 1e-4,
        inference_model: Any = None,
        grad_norm_ref: str = 'x0'
    ):
        """
        Args:
            method: One of 'xt_direct', 'xt_principled', 'xt_lgd', 'xt_sampling', 'xt_sampling_jacobian'
            sigma_min: Minimum noise scale in flow matching
            num_samples: Number of samples for sampling-based methods
            max_lambda: Maximum lambda to prevent explosion at t->1
            jacobian_reg: Regularization for Jacobian computation
            grad_norm_ref: Gradient scaling reference. One of:
                - 'x0': Scale gradient based on ratio of ||grad_x0|| / ||grad_xt||
                - 'const': Scale gradient to constant magnitude (0.06)
                - 'none': No scaling (scale_factor = 1.0)
        """
        super().__init__(sigma_min, inference_model=inference_model)
        assert method in [
            'xt_direct', 'xt_principled', 'xt_lgd',
            'xt_sampling', 'xt_sampling_jacobian'
        ]
        self.method = method
        self.num_samples = num_samples
        self.max_lambda = max_lambda
        self.jacobian_reg = jacobian_reg
        self.grad_norm_ref = grad_norm_ref

    def get_gradient_mode(self) -> str:
        return 'xt'

    def _compute_adaptive_scaling(
        self,
        grad_x0: torch.Tensor,
        grad_xt: torch.Tensor,
        loss_dict: Dict[str, Any]
    ) -> torch.Tensor:
        """Compute adaptive gradient scaling factor.

        Args:
            grad_x0: Gradient w.r.t. x0
            grad_xt: Gradient w.r.t. xt
            loss_dict: Dictionary to store gradient statistics

        Returns:
            scale_factor: Scalar or tensor to scale grad_xt
        """
        # Compute L2 norms
        grad_x0_l2 = (grad_x0**2).mean().sqrt()
        grad_xt_l2 = (grad_xt**2).mean().sqrt()
        grad_diff_l2 = ((grad_x0 - grad_xt)**2).mean().sqrt()

        # Compute scale factor based on grad_norm_ref
        if self.grad_norm_ref == 'x0':
            # Scale based on ratio of grad norms
            scale_factor = grad_x0_l2 / (grad_xt_l2 + 1e-5) * 10
        elif self.grad_norm_ref == 'const':
            # Scale to constant magnitude
            scale_factor = 0.06 / (grad_xt_l2 + 1e-5) * 10
        elif self.grad_norm_ref == 'none':
            # No scaling
            scale_factor = 1.0
        else:
            raise ValueError(f"Unknown grad_norm_ref: {self.grad_norm_ref}")

        # Update loss dict with gradient statistics
        loss_dict.update({
            "l2_grad_x0": grad_x0_l2.item(),
            "l2_grad_xt": grad_xt_l2.item(),
            "l2_grad_diff": grad_diff_l2.item(),
            "l2_grad_scale_factor": scale_factor.item() if isinstance(scale_factor, torch.Tensor) else scale_factor
        })

        return scale_factor

    def _compute_single_guidance_step(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        loss_strategy: GuidanceLoss,
        **model_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, GuidanceIntermediates]:
        """Compute g_xt for a single guidance step.

        Dispatches to the appropriate xt-based method.

        Args:
            context: Runtime context with x_t, t, model, decoder, etc.
            inputs: Guidance inputs (target_points, target_directions)
            config: GuidanceConfig
            loss_strategy: GuidanceLoss instance
            **model_kwargs: Additional parameters for model inference

        Returns:
            g_xt: Guidance velocity for this step [B, C, D, H, W]
            v_pred: Predicted velocity from model
            intermediates: GuidanceIntermediates
        """

        # Dispatch to appropriate method
        if self.method == 'xt_direct':
            return self._xt_direct(context, inputs, config, loss_strategy, **model_kwargs)
        elif self.method == 'xt_principled':
            return self._xt_principled(context, inputs, config, loss_strategy, **model_kwargs)
        elif self.method == 'xt_lgd':
            return self._xt_lgd(context, inputs, config, loss_strategy, **model_kwargs)
        elif self.method == 'xt_sampling':
            return self._xt_sampling(context, inputs, config, loss_strategy, **model_kwargs)
        elif self.method == 'xt_sampling_jacobian':
            return self._xt_sampling_jacobian(context, inputs, config, loss_strategy, **model_kwargs)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _xt_direct(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        loss_strategy: GuidanceLoss,
        **model_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, GuidanceIntermediates]:
        """Direct gradient on xt.

        IMPORTANT: Decode x0 (predicted from xt), not xt directly.
        Gradient flows: loss(voxel(x0(xt))) -> xt through x0.
        """
        t_scalar = context.t.item() if isinstance(context.t, torch.Tensor) and context.t.numel() == 1 else float(context.t)

        # Enable gradients on xt
        x_t_grad = context.x_t.clone().requires_grad_(True)

        with torch.enable_grad():
            # Get model prediction - gradient flows through inference!
            v_pred = self._inference_model(context.model, x_t_grad, context.t, context.cond, enable_grad=True, **model_kwargs)

            # Predict x0 from xt using v_pred (gradient flows through this)
            x_0_pred = self._v_to_x0(x_t_grad, t_scalar, v_pred)

            # Decode x0 to voxel grid (NOT xt!)
            voxel_grid = context.decoder(x_0_pred)

            # Create updated context for loss computation with x_t_grad
            context_grad = replace(context, x_t=x_t_grad)

            # Compute loss with new structured parameters
            loss_computation = loss_strategy.compute_loss(
                x_0=x_0_pred,
                voxel_grid=voxel_grid,
                context=context_grad,
                inputs=inputs,
                config=config,
                **model_kwargs
            )

            loss = loss_computation.loss
            loss_dict = loss_computation.loss_dict
            source_info = loss_computation.source_info

            # Compute gradient w.r.t. x0 (for scaling reference)
            grad_x0 = torch.autograd.grad(
                outputs=loss,
                inputs=x_0_pred,
                retain_graph=True,
                create_graph=False
            )[0]

            # Compute gradient w.r.t. xt (flows through x0)
            grad_xt = torch.autograd.grad(
                outputs=loss,
                inputs=x_t_grad,
                create_graph=False
            )[0]

            # Apply adaptive gradient scaling
            scale_factor = self._compute_adaptive_scaling(grad_x0, grad_xt, loss_dict)
            grad_xt = grad_xt * scale_factor

        # Guidance velocity = strength * gradient
        g_xt = config.guidance_strength * grad_xt

        # Create intermediates
        intermediates = GuidanceIntermediates(
            x_0_pred=x_0_pred.detach(),
            total_loss=loss.detach(),
            loss_dict=loss_dict,
            extras={'source_info': source_info}  # Visualization data
        )

        return g_xt.detach(), v_pred.detach(), intermediates

    def _xt_principled(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        loss_strategy: GuidanceLoss,
        **model_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, GuidanceIntermediates]:
        """Principled xt-based guidance with lambda weighting.

        Uses weighting: lambda(t) = (1-t) / (sigma_min + (1-sigma_min)*t)
        to account for the relationship between xt and x0.
        """
        t_scalar = context.t.item() if isinstance(context.t, torch.Tensor) and context.t.numel() == 1 else float(context.t)

        # Compute lambda weighting
        lambda_t = (1 - t_scalar) / (self.sigma_min + (1 - self.sigma_min) * t_scalar)
        lambda_t = min(lambda_t, self.max_lambda)  # Prevent explosion at t->1

        # Enable gradients on xt
        x_t_grad = context.x_t.clone().requires_grad_(True)

        with torch.enable_grad():
            # Get model prediction - gradient flows through inference!
            v_pred = self._inference_model(context.model, x_t_grad, context.t, context.cond, **model_kwargs)

            # Predict x0 from xt using v_pred (gradient flows through this)
            x_0_pred = self._v_to_x0(x_t_grad, t_scalar, v_pred)

            # Decode x0 to voxel grid (NOT xt!)
            voxel_grid = context.decoder(x_0_pred)

            # Create updated context with x_t_grad
            context_grad = replace(context, x_t=x_t_grad)

            # Compute loss with new structured parameters
            loss_computation = loss_strategy.compute_loss(
                x_0=x_0_pred,
                voxel_grid=voxel_grid,
                context=context_grad,
                inputs=inputs,
                config=config,
                **model_kwargs
            )

            loss = loss_computation.loss
            loss_dict = loss_computation.loss_dict

            # Compute gradient w.r.t. x0 (for scaling reference)
            grad_x0 = torch.autograd.grad(
                outputs=loss,
                inputs=x_0_pred,
                retain_graph=True,
                create_graph=False
            )[0]

            # Compute gradient w.r.t. xt (flows through x0)
            grad_xt = torch.autograd.grad(
                outputs=loss,
                inputs=x_t_grad,
                create_graph=False
            )[0]

            # Apply adaptive gradient scaling
            scale_factor = self._compute_adaptive_scaling(grad_x0, grad_xt, loss_dict)
            grad_xt = grad_xt * scale_factor

        # Apply lambda weighting
        g_xt = -config.guidance_strength * lambda_t * grad_xt

        loss_dict['lambda_t'] = torch.tensor(lambda_t, device=loss.device)

        # Create intermediates
        intermediates = GuidanceIntermediates(
            x_0_pred=x_0_pred.detach(),
            total_loss=loss.detach(),
            loss_dict=loss_dict,
            extras={'source_info': loss_computation.source_info}  # Visualization data
        )

        return g_xt.detach(), v_pred.detach(), intermediates

    def _xt_lgd(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        loss_strategy: GuidanceLoss,
        **model_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, GuidanceIntermediates]:
        """Latent Gradient Descent (LGD) method.

        Similar to x0-based but works in xt space with model guidance.
        """
        t_scalar = context.t.item() if isinstance(context.t, torch.Tensor) and context.t.numel() == 1 else float(context.t)

        # Enable gradients on xt
        x_t_grad = context.x_t.clone().requires_grad_(True)

        with torch.enable_grad():
            # Get model prediction - gradient flows through inference!
            v_pred = self._inference_model(context.model, x_t_grad, context.t, context.cond, **model_kwargs)

            # Predict x0 from xt using v_pred
            x_0_pred = self._v_to_x0(x_t_grad, t_scalar, v_pred)

            # Decode x0
            voxel_grid = context.decoder(x_0_pred)

            # Create updated context with x_t_grad
            context_grad = replace(context, x_t=x_t_grad)

            # Compute loss with new structured parameters
            loss_computation = loss_strategy.compute_loss(
                x_0=x_0_pred,
                voxel_grid=voxel_grid,
                context=context_grad,
                inputs=inputs,
                config=config,
                **model_kwargs
            )

            loss = loss_computation.loss
            loss_dict = loss_computation.loss_dict

            # Compute gradient w.r.t. x0 (for scaling reference)
            grad_x0 = torch.autograd.grad(
                outputs=loss,
                inputs=x_0_pred,
                retain_graph=True,
                create_graph=False
            )[0]

            # Gradient w.r.t. xt (through x0)
            grad_xt = torch.autograd.grad(
                outputs=loss,
                inputs=x_t_grad,
                create_graph=False
            )[0]

            # Apply adaptive gradient scaling
            scale_factor = self._compute_adaptive_scaling(grad_x0, grad_xt, loss_dict)
            grad_xt = grad_xt * scale_factor

        # Guidance velocity
        g_xt = -config.guidance_strength * grad_xt

        # Create intermediates
        intermediates = GuidanceIntermediates(
            x_0_pred=x_0_pred.detach(),
            total_loss=loss.detach(),
            loss_dict=loss_dict,
            extras={'source_info': loss_computation.source_info}  # Visualization data
        )

        return g_xt.detach(), v_pred.detach(), intermediates

    def _xt_sampling(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        loss_strategy: GuidanceLoss,
        **model_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, GuidanceIntermediates]:
        """Sampling-based gradient estimation.

        Samples multiple noise perturbations and estimates gradient via finite differences.
        """
        t_scalar = context.t.item() if isinstance(context.t, torch.Tensor) and context.t.numel() == 1 else float(context.t)

        # Get model prediction for current x_t
        with torch.no_grad():
            v_pred = self._inference_model(context.model, context.x_t, context.t, context.cond, **model_kwargs)

        # Compute base loss (from x0, not xt!)
        with torch.no_grad():
            x_0_base = self._v_to_x0(context.x_t, t_scalar, v_pred)
            voxel_grid_base = context.decoder(x_0_base)
            loss_base_computation = loss_strategy.compute_loss(
                x_0=x_0_base,
                voxel_grid=voxel_grid_base,
                context=context,
                inputs=inputs,
                config=config,
                **model_kwargs
            )
            loss_base = loss_base_computation.loss

        # Sample perturbations
        grad_estimate = torch.zeros_like(context.x_t)
        epsilon = 0.01  # Perturbation scale

        for _ in range(self.num_samples):
            # Random perturbation direction
            direction = torch.randn_like(context.x_t)
            direction = direction / (direction.norm() + 1e-8)

            # Perturbed state
            x_t_perturbed = context.x_t + epsilon * direction

            with torch.no_grad():
                # Predict x0 from perturbed xt (NOT decode xt directly!)
                x_0_perturbed = self._v_to_x0(x_t_perturbed, t_scalar, v_pred)
                voxel_grid_perturbed = context.decoder(x_0_perturbed)

                # Create updated context with perturbed x_t
                context_perturbed = replace(context, x_t=x_t_perturbed)

                loss_perturbed_computation = loss_strategy.compute_loss(
                    x_0=x_0_perturbed,
                    voxel_grid=voxel_grid_perturbed,
                    context=context_perturbed,
                    inputs=inputs,
                    config=config,
                    **model_kwargs
                )
                loss_perturbed = loss_perturbed_computation.loss

            # Finite difference gradient estimate
            loss_diff = loss_perturbed - loss_base
            grad_estimate += (loss_diff / epsilon) * direction

        # Average over samples
        grad_estimate = grad_estimate / self.num_samples

        # Guidance velocity
        g_xt = -config.guidance_strength * grad_estimate

        loss_dict = loss_base_computation.loss_dict
        loss_dict['num_samples'] = torch.tensor(self.num_samples, device=loss_base.device)

        # Create intermediates
        intermediates = GuidanceIntermediates(
            x_0_pred=x_0_base.detach(),  # x_0 from base (unguided)
            total_loss=loss_base.detach(),
            loss_dict=loss_dict,
            extras={'source_info': loss_base_computation.source_info}  # Visualization data
        )

        return g_xt.detach(), v_pred.detach(), intermediates

    def _xt_sampling_jacobian(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        loss_strategy: GuidanceLoss,
        **model_kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, GuidanceIntermediates]:
        """Sampling-based with Jacobian regularization.

        Similar to sampling but adds regularization based on Jacobian of decoder.
        """
        # Start with sampling-based estimate
        g_xt, v_pred, intermediates = self._xt_sampling(
            context, inputs, config, loss_strategy, **model_kwargs
        )

        # Add Jacobian regularization (simplified - could be expanded)
        # This encourages smooth changes in xt space
        jacobian_penalty = self.jacobian_reg * g_xt.norm()
        g_xt = g_xt * (1.0 / (1.0 + jacobian_penalty.item()))

        intermediates.loss_dict['jacobian_penalty'] = jacobian_penalty

        return g_xt, v_pred, intermediates

    def _v_to_x0(self, x_t: torch.Tensor, t: float, v: torch.Tensor) -> torch.Tensor:
        """Convert velocity to x0 prediction."""
        return (1 - self.sigma_min) * x_t - (self.sigma_min + (1 - self.sigma_min) * t) * v
