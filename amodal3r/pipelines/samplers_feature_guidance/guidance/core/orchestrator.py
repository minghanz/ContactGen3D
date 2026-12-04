"""
Main orchestrator for guidance computation.

Coordinates loss computation and gradient computation.
"""
from typing import Tuple, Dict, Any, Optional
import torch

from .data_structures import (
    GuidanceConfig, GuidanceResult, GuidanceIntermediates,
    GuidanceInputs, GuidanceContext
)
from ..losses.base import GuidanceLoss
from ..gradients.base import GradientComputer


class GuidanceOrchestrator:
    """Main interface for applying guidance.

    Coordinates the two-layer architecture:
    1. Loss computation (GuidanceLoss)
    2. Gradient computation (GradientComputer) - This governs the whole process including recurrent/multigrad

    Can also handle no-guidance case (using NoGuidance gradient computer).
    """

    def __init__(
        self,
        gradient_computer: GradientComputer,
        loss_strategy: GuidanceLoss = None,
        config: GuidanceConfig = None,
        multi_step_schedule: Optional[Dict] = None
    ):
        """
        Args:
            gradient_computer: GradientComputer for computing guidance velocity (governs iterations)
                - Can be NoGuidance for unguided sampling
            loss_strategy: GuidanceLoss instance for computing loss (required unless NoGuidance)
            config: GuidanceConfig with all parameters (required unless NoGuidance)
            multi_step_schedule: Optional dictionary mapping timesteps/steps to dynamic guidance parameters
                Format: {
                    'step_0': {'multi_gradient_iterations': 5, 'recurrent_iterations': 2, 'guidance_strength_multiplier': 1.5},
                    't_0.950': {'guidance_strength_multiplier': 2.0},
                    ...
                }
        """
        self.gradient_computer = gradient_computer
        self.loss_strategy = loss_strategy
        self.config = config
        self.multi_step_schedule = multi_step_schedule or {}

        # Check if this is no-guidance mode
        self.is_no_guidance = (gradient_computer.get_gradient_mode() == 'none')

        if not self.is_no_guidance:
            # Guided mode requires loss_strategy and config
            if loss_strategy is None or config is None:
                raise ValueError(
                    "loss_strategy and config are required for guided mode. "
                    "Use NoGuidance gradient computer for unguided sampling."
                )
            # Validate configuration
            self._validate_config()

    def _validate_config(self):
        """Validate that configuration is consistent."""
        # Check multigrad only works with x0
        if self.config.num_multigrad > 1:
            if self.gradient_computer.get_gradient_mode() != 'x0':
                raise ValueError(
                    "num_multigrad > 1 requires x0-based gradient computation. "
                    f"Got: {self.gradient_computer.get_gradient_mode()}"
                )

        # Check loss space matches guidance type
        if self.config.guidance_type == 'interpolation':
            if self.loss_strategy.get_loss_space() != 'voxel':
                raise ValueError(
                    "Interpolation guidance requires voxel loss space. "
                    f"Got: {self.loss_strategy.get_loss_space()}"
                )

    def apply_guidance(
        self,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        **model_kwargs
    ) -> Tuple[GuidanceResult, 'GuidanceIntermediates']:
        """Apply guidance and update state in time.

        The gradient_computer governs the whole process including:
        - Outer loop (recurrent): Handled in GradientComputer base class
        - Inner computation: X0Gradient (with optional multigrad), XtGradient, or NoGuidance

        Args:
            context: Runtime context containing x_t, t, t_prev, step_idx, model, decoder, and all supporting structures
            inputs: Guidance inputs (target_points, target_directions)
            **model_kwargs: Additional parameters for model inference (cond, neg_cond, etc.)

        Returns:
            Tuple of (GuidanceResult, GuidanceIntermediates):
                - GuidanceResult: Contains guidance_velocity, predicted_velocity, x_t_prev, debug_info
                - GuidanceIntermediates: Contains x_0_pred, total_loss, loss_dict, error_dict, extras
        """
        # Compute dt
        t_scalar = context.t.item() if isinstance(context.t, torch.Tensor) and context.t.numel() == 1 else float(context.t)
        t_prev_scalar = context.t_prev.item() if isinstance(context.t_prev, torch.Tensor) and context.t_prev.numel() == 1 else float(context.t_prev)
        dt = t_scalar - t_prev_scalar

        # Get step-specific parameters from schedule
        step_params = self._get_multi_step_params(t_scalar, context.step_idx)

        # Create a temporary config with updated parameters for this step
        if not self.is_no_guidance:
            # Store original config values
            original_num_multigrad = self.config.num_multigrad
            original_num_recurrent = self.config.num_recurrent
            original_guidance_strength = self.config.guidance_strength

            # Update config with schedule parameters
            self.config.num_multigrad = step_params['num_multigrad']
            self.config.num_recurrent = step_params['num_recurrent']
            self.config.guidance_strength = original_guidance_strength * step_params['guidance_strength_multiplier']

        # Gradient computer governs the whole process
        # It handles recurrent iterations and calls loss_strategy as needed
        # Returns: (g_xt, v_pred, intermediates)
        g_xt, v_pred, intermediates = self.gradient_computer.compute_guidance_velocity(
            context=context,
            inputs=inputs,
            config=self.config,
            loss_strategy=self.loss_strategy,
            **model_kwargs
        )

        # Update x_t in time: x_t_prev = x_t - dt * (v_pred + guidance_strength * g_xt)
        # Using Euler step
        if self.is_no_guidance:
            # No guidance: just use v_pred
            v_total = v_pred
            guidance_strength = 0.0
        else:
            # Guided: v_total = v_pred + g_xt (guidance_strength is processed in gradient computation)
            guidance_strength = self.config.guidance_strength
            print("Guidance strength:", guidance_strength)
            print("Max guidance velocity:", g_xt.abs().max().item())
            print("Max predicted velocity:", v_pred.abs().max().item())
            v_total = v_pred + g_xt

        x_t_prev = context.x_t - dt * v_total

        # Create result with current (scheduled) config values
        debug_info = {
            'gradient_mode': self.gradient_computer.get_gradient_mode(),
            'dt': dt,
            't': t_scalar,
            't_prev': t_prev_scalar,
            'guidance_strength': guidance_strength,
            'is_no_guidance': self.is_no_guidance
        }

        if not self.is_no_guidance:
            # Add guided-specific debug info with scheduled values
            debug_info.update({
                'guidance_type': self.config.guidance_type,
                'loss_space': self.loss_strategy.get_loss_space(),
                'num_recurrent': self.config.num_recurrent,
                'num_multigrad': self.config.num_multigrad,
                'guidance_strength_multiplier': step_params['guidance_strength_multiplier']
            })

            # Restore original config values after computation and logging
            self.config.num_multigrad = original_num_multigrad
            self.config.num_recurrent = original_num_recurrent
            self.config.guidance_strength = original_guidance_strength

        result = GuidanceResult(
            guidance_velocity=g_xt,
            predicted_velocity=v_pred,
            x_t_prev=x_t_prev,
            debug_info=debug_info
        )

        return result, intermediates

    def get_config(self) -> GuidanceConfig:
        """Return the guidance configuration."""
        return self.config

    def update_config(self, **kwargs):
        """Update configuration parameters.

        Args:
            **kwargs: Parameters to update (e.g., guidance_strength=2.0)
        """
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            else:
                raise ValueError(f"Unknown config parameter: {key}")

        # Re-validate after update
        self._validate_config()

    def _get_max_key_by_value(self, keys: list, current_value: float, prefix: str) -> Optional[str]:
        """Get the largest key with the given prefix whose value is <= current_value."""
        filtered_keys = [k for k in keys if k.startswith(prefix)]
        if not filtered_keys:
            return None

        value_key_pairs = []
        for k in filtered_keys:
            try:
                val = float(k.split("_", 1)[1])
                if val <= current_value:
                    value_key_pairs.append((val, k))
            except (ValueError, IndexError):
                continue

        if not value_key_pairs:
            return None

        # Return the key with the maximum value
        best_val, best_key = max(value_key_pairs, key=lambda x: x[0])
        return best_key

    def _get_multi_step_params(self, t: float, step_idx: int) -> Dict:
        """Get multi-step guidance parameters for current timestep/step.

        Uses the largest step/timestep key that is no larger than the current step.
        For example, if schedule has step_0, step_5, step_10, then:
        - step 9 uses step_5 parameters
        - step 14 uses step_10 parameters

        Args:
            t: current timestep (float)
            step_idx: current step index (int)

        Returns:
            Dictionary with keys: 'num_multigrad', 'num_recurrent', 'guidance_strength_multiplier'
        """
        if not self.multi_step_schedule:
            # No schedule defined, use default values from config
            return {
                'num_multigrad': self.config.num_multigrad if not self.is_no_guidance else 1,
                'num_recurrent': self.config.num_recurrent if not self.is_no_guidance else 1,
                'guidance_strength_multiplier': 1.0
            }

        schedule_params = {}

        # First, try exact timestep match
        timestep_key = f"t_{t:.3f}"
        if timestep_key in self.multi_step_schedule:
            schedule_params = self.multi_step_schedule[timestep_key]
        else:
            best_timestep_key = self._get_max_key_by_value(
                list(self.multi_step_schedule.keys()), t, prefix="t_"
            )
            if best_timestep_key is not None:
                schedule_params = self.multi_step_schedule[best_timestep_key]

        # If no timestep match, try step-based matching
        if not schedule_params:
            # First try exact step match
            step_key = f"step_{step_idx}"
            if step_key in self.multi_step_schedule:
                schedule_params = self.multi_step_schedule[step_key]
            else:
                best_step_key = self._get_max_key_by_value(
                    list(self.multi_step_schedule.keys()), step_idx, prefix="step_"
                )
                if best_step_key is not None:
                    schedule_params = self.multi_step_schedule[best_step_key]

        # Extract parameters from found schedule or use defaults from config
        if not self.is_no_guidance:
            num_multigrad = schedule_params.get('multi_gradient_iterations', self.config.num_multigrad)
            num_recurrent = schedule_params.get('recurrent_iterations', self.config.num_recurrent)
        else:
            num_multigrad = 1
            num_recurrent = 1

        strength_mult = schedule_params.get('guidance_strength_multiplier', 1.0)

        return {
            'num_multigrad': num_multigrad,
            'num_recurrent': num_recurrent,
            'guidance_strength_multiplier': strength_mult
        }
