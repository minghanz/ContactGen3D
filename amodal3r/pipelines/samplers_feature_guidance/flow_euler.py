from copy import deepcopy
from typing import *
import torch
import numpy as np
from tqdm import tqdm
from easydict import EasyDict as edict
from .base import Sampler
from .classifier_free_guidance_mixin import ClassifierFreeGuidanceSamplerMixin
from .guidance_interval_mixin import GuidanceIntervalSamplerMixin
from .voxel_guidance import create_guidance_strategy, VoxelGuidanceBase, _find_occupied_voxels, _voxel_to_world
from .xt_guidance import create_extended_guidance_strategy, GuidanceMode, ExtendedGuidanceBase
from wis3d import Wis3D
from amodal3r.utils.optional_wandb import wandb
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Import new visualization system
from amodal3r.visualization import VoxelVisualizer
from .feature_guidance import (
    run_model_with_feature_taps,
    compute_feature_guidance_loss,
    apply_feature_guidance_step,
    compute_contact_feature_guidance_loss,
    compute_contact_feature_similarity_stats,
)

# Import new refactored guidance system
from .guidance import GuidanceOrchestrator
from .guidance.gradients import X0Gradient, XtGradient, NoGuidance
from .guidance.losses import InterpolationLoss, TemplateLoss
from .guidance.core import GuidanceConfig


class FlowEulerSampler(Sampler):
    """
    Generate samples from a flow-matching model using Euler sampling.

    Args:
        sigma_min: The minimum scale of noise in flow.
    """

    def __init__(
            self,
            sigma_min: float,
            guidance_strategy: str = "sampled_ray",
            guidance_kwargs: Optional[Dict] = None,
            guidance_mode: str = "pre_dn",
            # "pre_dn", "post_dn", "translation_x/y/z", "none", "drag_pre", "drag_post"
            # "xt_direct", "xt_principled", "xt_lgd", "xt_sampling", "xt_sampling_jacobian"
            pre_denoising_mode: str = "interpolate_x0",  # "interpolate_x0", "copy_x0", "at_xt"
            use_new_visualizer: bool = True,  # Use new VoxelVisualizer system
            # Multi-step guidance parameters
            multi_gradient_iterations: int = 1,  # Number of gradient descent iterations per timestep
            recurrent_iterations: int = 1,  # Number of recurrent guidance iterations per timestep
            multi_step_schedule: Optional[Dict] = None,  # Custom schedule for multi-step guidance
            guidance_strength: float = 1.0,  # Learning rate for gradient descent guidance
            # New xt-based guidance parameters
            xt_guidance_mode: Optional[str] = None,  # Override guidance_mode for xt-based methods
            num_samples: int = 10,  # Number of samples for sampling-based methods
            max_lambda: float = 100.0,  # Maximum lambda to prevent explosion at t->1
            jacobian_reg: float = 1e-4,  # Jacobian regularization
            # New refactored guidance system
            use_new_guidance: bool = False,  # Use refactored GuidanceOrchestrator system
    ):
        self.sigma_min = sigma_min
        self.guidance_mode = guidance_mode
        self.pre_denoising_mode = pre_denoising_mode
        self.use_new_visualizer = use_new_visualizer
        self.use_new_guidance = use_new_guidance

        # Multi-step guidance parameters
        self.multi_gradient_iterations = multi_gradient_iterations
        self.recurrent_iterations = recurrent_iterations
        self.guidance_strength = guidance_strength
        self.multi_step_schedule = multi_step_schedule or {}

        # New xt-based guidance parameters
        self.xt_guidance_mode = xt_guidance_mode or guidance_mode
        self.num_samples = num_samples
        self.max_lambda = max_lambda
        self.jacobian_reg = jacobian_reg

        # Determine if we're using xt-based guidance
        xt_guidance_modes = ["xt_direct", "xt_principled", "xt_lgd", "xt_sampling", "xt_sampling_jacobian"]
        self.use_xt_guidance = self.xt_guidance_mode in xt_guidance_modes

        # Initialize new visualizer if available
        if self.use_new_visualizer:
            self.voxel_visualizer = VoxelVisualizer()
        else:
            self.voxel_visualizer = None

        # Initialize new guidance orchestrator if requested
        self.orchestrator = None
        if self.use_new_guidance:
            self._init_new_guidance_orchestrator(guidance_strategy, guidance_kwargs)
            print(f"Initialized with NEW guidance orchestrator")
            print(f"Guidance mode: {self.guidance_mode}")
            print(f"Multi-gradient iterations: {self.multi_gradient_iterations}")
            print(f"Recurrent iterations: {self.recurrent_iterations}")
            return  # Skip old guidance strategy initialization

        # Initialize old guidance strategy
        guidance_kwargs = guidance_kwargs or {}
        if self.use_xt_guidance:
            # Map guidance modes to GuidanceMode enum
            mode_mapping = {
                "xt_direct": GuidanceMode.XT_DIRECT,
                "xt_principled": GuidanceMode.XT_PRINCIPLED,
                "xt_lgd": GuidanceMode.XT_LGD,
                "xt_sampling": GuidanceMode.XT_SAMPLING,
                "xt_sampling_jacobian": GuidanceMode.XT_SAMPLING_JACOBIAN,
            }
            guidance_mode_enum = mode_mapping[self.xt_guidance_mode]

            # Add xt-based parameters to guidance kwargs
            guidance_kwargs.update({
                'num_samples': num_samples,
                'max_lambda': max_lambda,
                'jacobian_reg': jacobian_reg,
            })

            self.guidance_strategy = create_extended_guidance_strategy(
                guidance_strategy, guidance_mode_enum, **guidance_kwargs
            )
            # Set parent sampler reference for CFG support
            self.guidance_strategy._parent_sampler = self
            print(f"Initialized with EXTENDED guidance strategy: {self.guidance_strategy.name}")
            print(f"XT Guidance mode: {self.xt_guidance_mode}")
        else:
            # Use original guidance strategy
            self.guidance_strategy = create_guidance_strategy(guidance_strategy, **guidance_kwargs)
            print(f"Initialized with guidance strategy: {self.guidance_strategy.name}")
            print(f"Guidance mode: {self.guidance_mode}")

        print(f"Multi-gradient iterations: {self.multi_gradient_iterations}")
        print(f"Recurrent iterations: {self.recurrent_iterations}")
        print(f"Guidance strength: {self.guidance_strength}")
        if not self.use_xt_guidance and self.guidance_mode == 'pre_dn':
            print(f"Pre-denoising mode: {self.pre_denoising_mode}")

    def _init_new_guidance_orchestrator(self, guidance_strategy: str, guidance_kwargs: Optional[Dict]):
        """Initialize the new refactored guidance orchestrator."""
        self.guidance_strategy_name = guidance_strategy
        # Determine guidance type based on guidance_mode
        if self.guidance_mode == "none":
            # No guidance
            self.orchestrator = GuidanceOrchestrator(
                gradient_computer=NoGuidance(sigma_min=self.sigma_min),
                multi_step_schedule=self.multi_step_schedule
            )
            return

        # Create gradient computer
        if self.use_xt_guidance:
            # XT-based gradient computer
            gradient_computer = XtGradient(
                method=self.xt_guidance_mode,
                sigma_min=self.sigma_min,
                num_samples=self.num_samples,
                max_lambda=self.max_lambda,
                jacobian_reg=self.jacobian_reg,
                inference_model=self,  # Pass sampler reference for mixed precision consistency
                grad_norm_ref=guidance_kwargs.get('grad_norm_ref')
            )
            gradient_mode = 'xt'
            xt_method = self.xt_guidance_mode
        else:
            # X0-based gradient computer
            gradient_computer = X0Gradient(sigma_min=self.sigma_min,
                                           inference_model=self)  # Pass sampler reference for mixed precision consistency
            gradient_mode = 'x0'
            xt_method = None

        # Create loss strategy
        if guidance_strategy in ['sampled_ray', 'nearest_voxel_line']:
            # Interpolation-based guidance
            loss_strategy = InterpolationLoss(method=guidance_strategy)
            guidance_type = 'interpolation'
            loss_space = 'voxel'
        elif guidance_strategy.startswith('drag'):
            # Template-based guidance (drag)
            # Determine loss space from guidance_mode
            if self.guidance_mode == 'feature':
                loss_space = 'feature'
            elif self.guidance_mode == 'voxel':
                loss_space = 'voxel'
            else:
                raise ValueError(f"Invalid guidance_mode for drag: {self.guidance_mode}. Must be 'feature' or 'voxel'.")

            # Only pass feature_loss_type when using feature space
            template_loss_kwargs = {
                'loss_space': loss_space,
                'neighborhood_size': guidance_kwargs.get('neighborhood_size'),
                'use_distance_weighting': guidance_kwargs.get('use_distance_weighting', False),
                'distance_mode': guidance_kwargs.get('distance_mode', 'per_pair'),
                'encoder': guidance_kwargs.get('encoder'),
            }
            if loss_space == 'feature':
                template_loss_kwargs['feature_loss_type'] = guidance_kwargs.get('feature_loss_type', 'l2')
            loss_strategy = TemplateLoss(**template_loss_kwargs)
            guidance_type = 'template'
        else:
            raise NotImplementedError(f"Loss strategy for {guidance_strategy} not implemented yet.")

        # Create config
        config_params = {
            'guidance_type': guidance_type,
            'loss_space': loss_space,
            'gradient_mode': gradient_mode,
            'xt_method': xt_method,
            'num_recurrent': self.recurrent_iterations,
            'num_multigrad': self.multi_gradient_iterations,
            'guidance_strength': self.guidance_strength,
            'w_positive': guidance_kwargs.get('w_pos'),
            'w_negative': guidance_kwargs.get('w_neg'),
        }

        # Add guidance-specific parameters
        if guidance_type == 'interpolation':
            config_params['interpolation_method'] = guidance_strategy

        # Add feature config for feature-based template guidance
        if guidance_type == 'template' and loss_space == 'feature':
            from .guidance.core.data_structures import FeatureConfig
            # Default to x0 features for now
            config_params['feature_config'] = FeatureConfig(feature_source='x0')
            # Add feature_loss_type to config
            config_params['feature_loss_type'] = guidance_kwargs.get('feature_loss_type', 'l2')

        config = GuidanceConfig(**config_params)

        # Create orchestrator
        self.orchestrator = GuidanceOrchestrator(
            gradient_computer=gradient_computer,
            loss_strategy=loss_strategy,
            config=config,
            multi_step_schedule=self.multi_step_schedule
        )

    def _setup_template_guidance(
            self,
            final_unguided_x0: torch.Tensor,
            decoder: Any,
            target_points: np.ndarray,
            mode: str
    ):
        """Setup template for template-based (drag) guidance in new system.

        Delegates to TemplateLoss.setup_from_reference() to do the actual work.

        Note: Reference x0 list for visualization is passed through guidance_extras
        at runtime, not during setup.

        Args:
            final_unguided_x0: Final x_0 from unguided denoising [B, C, D, H, W]
            decoder: Decoder function to convert latent to voxel occupancy
            target_points: Target points in world coordinates [N, 3]
            mode: 'voxel' or 'feature'
        """
        # Convert target points to torch tensor
        target_points_torch = torch.tensor(target_points, device=final_unguided_x0.device, dtype=torch.float32)
        if target_points_torch.ndim == 1:
            target_points_torch = target_points_torch.unsqueeze(0)

        # Get loss strategy and call its setup method
        loss_strategy = self.orchestrator.loss_strategy
        if isinstance(loss_strategy, TemplateLoss):
            loss_strategy.setup_from_reference(
                final_unguided_x0=final_unguided_x0,
                decoder=decoder,
                target_points=target_points_torch,
            )
            print(f"Template setup complete for {mode} mode")
        else:
            raise ValueError(f"Expected TemplateLoss, got {type(loss_strategy)}")

    def _get_max_key_by_value(self, keys: List[str], current_value: float, prefix: str) -> Optional[str]:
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

    def _get_multi_step_params(self, t: float, step_idx: int) -> dict:
        """Get multi-step guidance parameters for current timestep.

        Uses the largest step/timestep key that is no larger than the current step.
        For example, if schedule has step_0, step_5, step_10, then:
        - step 9 uses step_5 parameters
        - step 14 uses step_10 parameters

        Args:
            t: current timestep
            step_idx: current step index

        Returns:
            (multi_gradient_iters, recurrent_iters, guidance_strength_multiplier)
        """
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

        # Extract parameters from found schedule or use defaults
        multi_grad_iters = schedule_params.get('multi_gradient_iterations', self.multi_gradient_iterations)
        recurrent_iters = schedule_params.get('recurrent_iterations', self.recurrent_iterations)
        strength_mult = schedule_params.get('guidance_strength_multiplier', 1.0)

        guidance_params_this_step = {
            'multi_gradient_iterations': multi_grad_iters,
            'recurrent_iterations': recurrent_iters,
            'guidance_strength_multiplier': strength_mult
        }

        return guidance_params_this_step

    def _eps_to_xstart(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (x_t - (self.sigma_min + (1 - self.sigma_min) * t) * eps) / (1 - t)

    def _xstart_to_eps(self, x_t, t, x_0):
        assert x_t.shape == x_0.shape
        return (x_t - (1 - t) * x_0) / (self.sigma_min + (1 - self.sigma_min) * t)

    def _v_to_xstart_eps(self, x_t, t, v):
        assert x_t.shape == v.shape
        eps = (1 - t) * v + x_t
        x_0 = (1 - self.sigma_min) * x_t - (self.sigma_min + (1 - self.sigma_min) * t) * v
        return x_0, eps

    def _xstart_to_v(self, x_t, t, x_0):
        """Convert x_0 prediction to velocity prediction for flow matching."""
        # x_0 + v * t = x_t
        # more precisely: x_0 + sigma*noise + v * t = x_t
        return ((1 - self.sigma_min) * x_t - x_0) / (self.sigma_min + (1 - self.sigma_min) * t)

    def _xprev_to_v(self, x_t, t, x_prev, t_prev):
        """Convert x_prev prediction to velocity prediction for flow matching."""
        # x_prev + v * (t - t_prev) = x_t
        return (x_t - x_prev) / (t - t_prev)

    def _inference_model(self, model, x_t, t, cond=None, enable_grad=False, **kwargs):
        t_tensor = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)

        # VRAM optimization for gradient-enabled inference (needed for xt-based guidance)
        if enable_grad and x_t.requires_grad:
            # Memory optimization: Clear cache and minimize memory footprint
            torch.cuda.empty_cache()

            # Force garbage collection
            import gc
            gc.collect()

            # Use mixed precision to save VRAM - use newer API
            with torch.amp.autocast('cuda', enabled=True, dtype=torch.float16):
                # Enable gradient checkpointing for all model layers if possible
                if hasattr(model, 'gradient_checkpointing_enable'):
                    model.gradient_checkpointing_enable()

                # Use checkpoint for the entire forward pass
                if hasattr(torch.utils.checkpoint, 'checkpoint'):
                    # Create a wrapper function for checkpointing
                    def checkpoint_fn(x, t_val, c):
                        return model(x, t_val, c, **kwargs)

                    result = torch.utils.checkpoint.checkpoint(
                        checkpoint_fn, x_t, t_tensor, cond,
                        use_reentrant=False,  # More memory efficient
                        preserve_rng_state=False  # Save memory
                    )
                else:
                    result = model(x_t, t_tensor, cond, **kwargs)

                # Restore gradient checkpointing state
                if hasattr(model, 'gradient_checkpointing_disable'):
                    model.gradient_checkpointing_disable()

                return result
        else:
            # Standard inference without gradient optimization
            return model(x_t, t_tensor, cond, **kwargs)

    def _apply_pre_denoising_guidance(self, x_t, t, model, cond, decoder, target_point,
                                      guidance_strength, target_direction: Optional[np.ndarray] = None,
                                      wis3d: Optional[Wis3D] = None, num_gradient_iterations: int = 1, **kwargs):
        """Apply guidance to the noisy latent x_t before denoising.

        This method estimates what x_0 would be from the current x_t, applies guidance
        to that estimate, and then modifies x_t to be more consistent with the guided x_0.
        """

        if self.pre_denoising_mode == "at_xt":
            if num_gradient_iterations > 1:
                x_t_guided, voxels_dict, loss_dict, error_dict = self._apply_multi_gradient_guidance(
                    x_t, decoder, target_point, guidance_strength, num_gradient_iterations,
                    target_direction=target_direction, wis3d=wis3d, t=t
                )
            else:
                x_t_guided, voxels_dict, loss_dict, error_dict = self.guidance_strategy.apply_guidance(
                    x_t, decoder, target_point, guidance_strength, target_direction=target_direction
                )
        else:
            # First, get an initial estimate of x_0 by denoising x_t with the current model
            # Quick forward pass to get initial x_0 estimate without guidance
            pred_v_temp = self._inference_model(model, x_t, t, cond, **kwargs)
            pred_x_0_temp, pred_noise_temp = self._v_to_xstart_eps(x_t=x_t, t=t, v=pred_v_temp)

            # Apply guidance to the estimated x_0 (with multi-gradient support)
            if num_gradient_iterations > 1:
                pred_x_0_guided, voxels_dict, loss_dict, error_dict = self._apply_multi_gradient_guidance(
                    pred_x_0_temp, decoder, target_point, guidance_strength, num_gradient_iterations,
                    target_direction=target_direction, wis3d=wis3d, t=t
                )
            else:
                pred_x_0_guided, voxels_dict, loss_dict, error_dict = self.guidance_strategy.apply_guidance(
                    pred_x_0_temp, decoder, target_point, guidance_strength, target_direction=target_direction
                )

            # Convert the guided x_0 back to the appropriate x_t level
            # Using the flow matching forward process

            # # Estimate the noise component from the original prediction
            # noise_estimate = (x_t - (1 - t) * pred_x_0_temp) / (self.sigma_min + (1 - self.sigma_min) * t)

            if self.pre_denoising_mode == "interpolate_x0":
                # Create new x_t based on guided x_0 but with same noise level
                x_t_guided = (1 - t) * pred_x_0_guided + (self.sigma_min + (1 - self.sigma_min) * t) * pred_noise_temp
            elif self.pre_denoising_mode == "copy_x0":
                x_t_guided = pred_x_0_guided - pred_x_0_temp + x_t

        # Add wis3d visualization if provided
        if wis3d is not None:
            self._add_wis3d_visualization(voxels_dict, wis3d, t)

        return x_t_guided, voxels_dict, loss_dict, error_dict

    def _apply_voxel_guidance(self, pred_x_0, decoder, target_point,
                              guidance_strength, target_direction: Optional[np.ndarray] = None,
                              wis3d: Optional[Wis3D] = None, t: Optional[float] = None,
                              num_gradient_iterations: int = 1):
        """Apply guidance using the configured guidance strategy with optional multi-gradient iterations."""

        if num_gradient_iterations > 1:
            # Use multi-gradient guidance
            pred_x_0_guided, voxels_dict, loss_dict, error_dict = self._apply_multi_gradient_guidance(
                pred_x_0, decoder, target_point, guidance_strength, num_gradient_iterations,
                target_direction=target_direction, wis3d=wis3d, t=t
            )
        else:
            # Use single-step guidance
            pred_x_0_guided, voxels_dict, loss_dict, error_dict = self.guidance_strategy.apply_guidance(
                pred_x_0, decoder, target_point, guidance_strength, target_direction=target_direction
            )

            # Add wis3d visualization if provided
            if wis3d is not None:
                self._add_wis3d_visualization(voxels_dict, wis3d, t)

        return pred_x_0_guided, voxels_dict, loss_dict, error_dict

    def _apply_drag_guidance(self, pred_x, ref_x, guidance_strength,
                             num_gradient_iterations: int = 1, decoder=None):
        """Apply drag guidance to the denoised prediction."""

        if num_gradient_iterations > 1:
            # Use multi-gradient guidance for drag
            pred_x_guided, loss_dict, error_dict = self._apply_multi_drag_guidance(
                pred_x, ref_x, guidance_strength, num_gradient_iterations, decoder
            )
            return pred_x_guided, loss_dict, error_dict
        else:
            if self.guidance_mode == 'feature':
                # Use feature-based drag guidance
                pred_x_prev = pred_x
                ref_x_prev = ref_x
                pred_x_prev_guided, loss_dict, error_dict = self.guidance_strategy.apply_guidance(
                    pred_x_prev, ref_x_prev, guidance_strength, mode='feature'
                )
                return pred_x_prev_guided, loss_dict, error_dict
            elif self.guidance_mode == 'voxel':
                assert decoder is not None, "Decoder must be provided for voxel-based guidance."
                # Use voxel-based drag guidance
                pred_x_0 = pred_x
                ref_ss = ref_x
                pred_x_0_guided, loss_dict, error_dict = self.guidance_strategy.apply_guidance(
                    pred_x_0, ref_ss, guidance_strength, decoder=decoder, mode='voxel'
                )
                return pred_x_0_guided, loss_dict, error_dict

    def _apply_multi_drag_guidance(self, pred_x, ref_x, guidance_strength,
                                   num_iterations: int = 1, decoder=None):
        """Apply multi-step drag guidance to the prediction."""
        pred_x_current = pred_x.clone()
        all_voxels_dicts = []

        for iter_idx in range(num_iterations):
            # Apply single guidance step
            if self.guidance_mode == 'feature':
                # Use feature-based drag guidance
                pred_x_prev = pred_x_current
                ref_x_prev = ref_x
                pred_x_current, loss_dict, error_dict = self.guidance_strategy.apply_guidance(
                    pred_x_prev, ref_x_prev, guidance_strength, mode='feature'
                )
            elif self.guidance_mode == 'voxel':
                assert decoder is not None, "Decoder must be provided for voxel-based guidance."
                # Use voxel-based drag guidance
                pred_x_0 = pred_x_current
                ref_ss = ref_x
                pred_x_current, loss_dict, error_dict = self.guidance_strategy.apply_guidance(
                    pred_x_0, ref_ss, guidance_strength, decoder=decoder, mode='voxel'
                )

        return pred_x_current, loss_dict, error_dict

    def _apply_multi_gradient_guidance(self, pred_x_0, decoder, target_point,
                                       guidance_strength, num_iterations: int = 1,
                                       target_direction: Optional[np.ndarray] = None,
                                       wis3d: Optional[Wis3D] = None, t: Optional[float] = None):
        """Apply multi-step gradient guidance to pred_x_0.

        This performs multiple iterations of gradient descent on pred_x_0 to iteratively
        improve the guidance towards the target points.

        Args:
            pred_x_0: initial prediction to guide
            decoder: decoder to convert latent to voxels
            target_point: target point(s) for guidance
            guidance_strength: base guidance strength
            num_iterations: number of gradient descent iterations
            target_direction: optional target directions
            wis3d: optional wis3d for visualization
            t: current timestep

        Returns:
            (guided_pred_x_0, combined_voxels_dict)
        """
        # Start with initial prediction
        pred_x_0_current = pred_x_0.clone()
        all_voxels_dicts = []

        for iter_idx in range(num_iterations):
            # Apply single guidance step
            pred_x_0_current, voxels_dict, loss_dict, error_dict = self.guidance_strategy.apply_guidance(
                pred_x_0_current, decoder, target_point, guidance_strength,
                target_direction=target_direction
            )

            # Store intermediate results
            all_voxels_dicts.append(voxels_dict)
            pred_x_0_prev = pred_x_0_current.clone()

            # Add iteration info to voxels dict
            if voxels_dict is not None:
                voxels_dict['gradient_iteration'] = iter_idx

        # Combine voxels dicts from all iterations
        if all_voxels_dicts:
            combined_voxels_dict = all_voxels_dicts[-1]  # Use final iteration as base
            # Add info about multi-gradient process
            combined_voxels_dict['multi_gradient_iterations'] = num_iterations
            combined_voxels_dict['all_iteration_dicts'] = all_voxels_dicts
        else:
            combined_voxels_dict = {}

        # Add wis3d visualization if provided
        if wis3d is not None:
            self._add_wis3d_visualization(combined_voxels_dict, wis3d, t)

        return pred_x_0_current, combined_voxels_dict, loss_dict, error_dict

    def _add_wis3d_visualization(self, voxels_dict: Dict, wis3d: Wis3D, t: float):
        """Add visualization to wis3d."""
        batch_idx = 0  # Visualize first batch

        # Add guidance voxels
        if 'guidance_voxels_world' in voxels_dict and len(voxels_dict['guidance_voxels_world']) > 0:
            guidance_world = voxels_dict['guidance_voxels_world'][batch_idx]
            if len(guidance_world) > 0:
                guidance_occ = voxels_dict['guidance_voxels_occ'][batch_idx]
                color_guidance = torch.sigmoid(torch.tensor(guidance_occ)).numpy()
                color_guidance = np.array([[255, 0, 0]]) * color_guidance[:, None]
                wis3d.add_voxel(guidance_world, 1 / 64, colors=color_guidance.astype(np.uint8),
                                name=f'guidance_voxels_{batch_idx}_{t:0.2f}')

        # Add occupied voxels after guidance
        if 'occupied_guided_voxels_world' in voxels_dict and len(voxels_dict['occupied_guided_voxels_world']) > 0:
            occupied_world = voxels_dict['occupied_guided_voxels_world'][batch_idx]
            if len(occupied_world) > 0:
                occupied_occ = voxels_dict['occupied_guided_voxels_occ'][batch_idx]
                color_occupied = torch.sigmoid(torch.tensor(occupied_occ)).numpy()
                color_occupied = np.array([[0, 255, 0]]) * color_occupied[:, None]
                wis3d.add_voxel(occupied_world, 1 / 64, colors=color_occupied.astype(np.uint8),
                                name=f'guided_occupied_{batch_idx}_{t:0.2f}')

        # # Add strategy-specific visualizations
        # if 'guidance_info' in voxels_dict and len(voxels_dict['guidance_info']) > 0:
        #     guidance_info = voxels_dict['guidance_info'][batch_idx]

        #     # For sampled ray guidance, visualize individual rays
        #     if 'ray_info' in guidance_info:
        #         from .voxel_guidance import _voxel_to_world
        #         for i, ray_info in enumerate(guidance_info['ray_info']):
        #             ray_voxels = ray_info['ray_voxels']
        #             if len(ray_voxels) > 0:
        #                 ray_world = _voxel_to_world(np.array(ray_voxels), resolution=64)
        #                 color_ray = np.array([[0, 0, 255]] * len(ray_world), dtype=np.uint8)
        #                 wis3d.add_voxel(ray_world, 1/64, colors=color_ray,
        #                               name=f'ray_{i}_{batch_idx}_{t:0.2f}')

    def _visualize_voxel_step(self, voxels_dict, step_idx, t, save_dir=None, method='scatter',
                              vis_keys=['guidance_voxels']):
        """Visualize voxels for a single denoising step."""

        cmaps = {
            'guidance_voxels': 'Reds',
            'opposite_guidance_voxels': 'Oranges',
            'occupied_guided_voxels': 'Blues',
            'occupied_pred_voxels': 'Blues',
            'NearestVoxelLine_voxels': 'Greens',
            'SampledRay_voxels': 'Purples'
        }
        name_from_keys = '-'.join(vis_keys)

        if method == 'scatter':
            # 3D scatter plot with fixed layout
            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection='3d')

            for key in vis_keys:
                key_world = f'{key}_world'
                key_occ = f'{key}_occ'

                if key_world in voxels_dict and len(voxels_dict[key_world]) > 0:
                    coords = voxels_dict[key_world][0]  # First batch
                    occ = voxels_dict[key_occ][0]

                    if len(coords) > 0:
                        cmap = cmaps.get(key, 'viridis')
                        sc_plot = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                                             c=occ, cmap=cmap, s=20, alpha=0.7,
                                             label=f'{key}')
                        # Create colorbar with closer spacing
                        # pad controls distance from main plot, smaller values bring colorbars closer
                        cbar = plt.colorbar(sc_plot, ax=ax, shrink=0.6, aspect=20)
                        # cbar.set_label(f'{key}', fontsize=8)

            # Add target point
            if 'target_point' in voxels_dict:
                target_point = voxels_dict['target_point']
                ax.scatter(target_point[:, 0], target_point[:, 1], target_point[:, 2],
                           c='black', s=50, marker='*', label='Target Point')

            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_xlim(-0.5, 0.5)
            ax.set_ylim(-0.5, 0.5)
            ax.set_zlim(-0.5, 0.5)
            # set view angle
            ax.view_init(elev=20, azim=-90)
            ax.legend()
            ax.set_title(f'Voxels at t={t:.2f} (Step {step_idx})')

            if save_dir:
                plt.savefig(f'{save_dir}/voxels_{name_from_keys}_step_{step_idx:03d}_t_{t:.2f}.png',
                            dpi=150, bbox_inches='tight')
            plt.close()

        else:
            raise NotImplementedError("Other visualization not implemented yet.")

    def _visualize_voxel_slice_step(self, voxels_dict, step_idx, t, save_dir=None,
                                    vis_key='slice_pred_voxels_z0'):
        """Visualize a single voxel slice at a specific timestep."""

        import matplotlib.pyplot as plt

        # Create a figure for the slice visualization
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))

        if vis_key in voxels_dict:
            slice_data = voxels_dict[vis_key]
            if len(slice_data) > 0:
                # Flip the y-axis to show y from bottom to top (instead of top to bottom)
                # slice_data has shape [nx, ny], we want nx horizontally and ny vertically
                # Need to transpose to show correctly: nx (horizontal) -> columns, ny (vertical) -> rows
                im_plot = ax.imshow(slice_data[0].T, cmap='viridis', interpolation='nearest', origin='lower')
                if np.isnan(slice_data[0]).any():
                    print(f"Warning: NaN values found in slice data at step {step_idx} and t={t:.2f}")
                if np.isinf(slice_data[0]).any():
                    print(f"Warning: Inf values found in slice data at step {step_idx} and t={t:.2f}")
                # Add colorbar
                cbar = plt.colorbar(im_plot, ax=ax, shrink=0.6, aspect=20)
                ax.set_title(f'{vis_key} at t={t:.2f} (Step {step_idx})')
                ax.set_xlabel('X (nx)')
                ax.set_ylabel('Y (ny)')
                # Set axis limits to range from -0.5 to dim-0.5
                ax.set_xlim(-0.5, slice_data[0].shape[1] - 0.5)
                ax.set_ylim(-0.5, slice_data[0].shape[0] - 0.5)
                # Set tick labels to range from -0.5 to 0.5
                x_ticks = np.linspace(-0.5, slice_data[0].shape[1] - 0.5, 11)
                y_ticks = np.linspace(-0.5, slice_data[0].shape[0] - 0.5, 11)
                x_labels = np.linspace(-0.5, 0.5, 11)
                y_labels = np.linspace(-0.5, 0.5, 11)
                ax.set_xticks(x_ticks)
                ax.set_yticks(y_ticks)
                ax.set_xticklabels([f'{x:.1f}' for x in x_labels])
                ax.set_yticklabels([f'{y:.1f}' for y in y_labels])
                ax.axis('on')

        if save_dir:
            plt.savefig(f'{save_dir}/voxels_{vis_key}_step_{step_idx:03d}_t_{t:.2f}.png',
                        dpi=150, bbox_inches='tight')
        plt.close()

    def _create_voxel_progression_collate(self, voxel_grids, timesteps, save_path, method='scatter',
                                          mode='gif', log_params: dict = {}):
        """Create animated GIF showing voxel progression."""

        try:
            from PIL import Image
            import os
            import tempfile

            temp_dir = tempfile.mkdtemp()

            # Different visualization combinations based on guidance strategy
            if self.guidance_mode == 'none':
                vis_keys_list = [['occupied_pred_voxels'], ['slice_pred_voxels_z0']]
            elif 'translation' in self.guidance_mode:
                vis_keys_list = [['occupied_pred_voxels']]
            elif hasattr(self.guidance_strategy, 'name'):
                if self.guidance_strategy.name == "SampledRay":
                    vis_keys_list = [['guidance_voxels', 'occupied_guided_voxels'],
                                     ['guidance_voxels', 'occupied_pred_voxels'], ['guidance_voxels'],
                                     ['opposite_guidance_voxels'], ['slice_pred_voxels_z0'], ['slice_guided_voxels_z0']]
                elif self.guidance_strategy.name == "Combined":
                    vis_keys_list = [['guidance_voxels', 'NearestVoxelLine_voxels', 'SampledRay_voxels'],
                                     ['guidance_voxels', 'occupied_pred_voxels'], ['guidance_voxels'],
                                     ['opposite_guidance_voxels']]
                else:  # NearestVoxelLine or others
                    vis_keys_list = [['guidance_voxels', 'occupied_guided_voxels'],
                                     ['guidance_voxels', 'occupied_pred_voxels'], ['guidance_voxels'],
                                     ['opposite_guidance_voxels'], ['slice_pred_voxels_z0'], ['slice_guided_voxels_z0']]
            else:
                vis_keys_list = [['occupied_pred_voxels']]

            for vis_keys in vis_keys_list:
                name_from_keys = '-'.join(vis_keys)
                print(f"Visualizing voxel progression with keys: {vis_keys}")
                if name_from_keys in ['slice_pred_voxels_z0', 'slice_guided_voxels_z0']:
                    for i, (voxel_grid, t) in enumerate(zip(voxel_grids, timesteps)):
                        self._visualize_voxel_slice_step(voxel_grid, i, t, temp_dir, vis_key=name_from_keys)
                else:
                    for i, (voxel_grid, t) in enumerate(zip(voxel_grids, timesteps)):
                        self._visualize_voxel_step(voxel_grid, i, t, temp_dir, method,
                                                   vis_keys=vis_keys)
                # Create GIF from saved images
                images = []
                for i in range(len(voxel_grids)):
                    img_path = f'{temp_dir}/voxels_{name_from_keys}_step_{i:03d}_t_{timesteps[i]:.2f}.png'
                    if os.path.exists(img_path):
                        images.append(Image.open(img_path))

                if images:
                    if mode == 'gif':
                        images[0].save(save_path + f"_{name_from_keys}.gif", save_all=True, append_images=images[1:],
                                       duration=500, loop=0)
                        print(f"Voxel collation GIF saved to {save_path}_{name_from_keys}.gif")
                    elif mode == 'png':
                        # Find the maximum dimensions to ensure all images are the same size
                        max_height = max(img.size[1] for img in images)
                        max_width = max(img.size[0] for img in images)

                        # Resize all images to the same size (pad with white background)
                        resized_images = []
                        for img in images:
                            # Create a new image with max dimensions and white background
                            new_img = Image.new('RGB', (max_width, max_height), (255, 255, 255))
                            # Paste the original image in the center
                            x_offset = (max_width - img.size[0]) // 2
                            y_offset = (max_height - img.size[1]) // 2
                            new_img.paste(img, (x_offset, y_offset))
                            resized_images.append(new_img)

                        # Convert PIL images to numpy arrays
                        image_arrays = [np.array(img) for img in resized_images]

                        # image_arrays = [np.array(img) for img in images]

                        # Stitch horizontally in chunks of max_row_width
                        max_row_width = 4
                        rows = []
                        for i in range(0, len(image_arrays), max_row_width):
                            row_arrays = image_arrays[i:i + max_row_width]
                            # Concatenate horizontally
                            row = np.concatenate(row_arrays, axis=1)
                            rows.append(row)

                        # Concatenate rows vertically
                        final_array = np.concatenate(rows, axis=0)

                        # Convert back to PIL and save
                        final_image = Image.fromarray(final_array)
                        final_image.save(save_path + f"_{name_from_keys}.png")
                        print(f"Voxel collation PNG saved to {save_path}_{name_from_keys}.png")
                        obj_name = log_params.get('obj_name')
                        wandb.log({f'{name_from_keys}/{obj_name}': wandb.Image(final_image)},
                                  step=log_params.get('step', 0))


        except ImportError:
            print("PIL not available, cannot create GIF")
        finally:
            # Cleanup temporary directory
            import shutil
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)

    def _get_model_prediction(self, model, x_t, t, cond=None, guidance_params=None, guidance_extras=None,
                              guidance_params_this_step=None,
                              step_idx: int = 0, t_prev: Optional[float] = None, **kwargs):
        # Extract guidance parameters
        target_point = guidance_params.get('target_point', None)
        target_direction = guidance_params.get('target_direction', None)
        guidance_strength = guidance_params.get('guidance_strength', None)
        grad_norm_ref = guidance_params.get('grad_norm_ref', None)
        decoder = guidance_extras.get('decoder', None)
        wis3d = guidance_extras.get('wis3d', None)

        # --- NEW: block-feature drag supervision (optional) ---
        use_block_features = guidance_params.get('use_block_features', False)
        feature_layers = guidance_params.get('feature_layers', None)  # e.g. [-1] or [11, 15]
        feature_unpatchify = guidance_params.get('feature_unpatchify', True)
        grad_norm_ref = guidance_params.get('grad_norm_ref', None)

        feature_guidance = guidance_params.get('feature_guidance', {}) or {}
        feature_guidance_enabled = feature_guidance.get('enabled', False)
        feature_layers_aliases = feature_guidance.get('layers', [])
        feature_layer_weights = feature_guidance.get('layer_weights', None)
        feature_target_feats = feature_guidance.get('target_feats', None)
        feature_mask_img = feature_guidance.get('mask_img', None)
        feature_step_size = feature_guidance.get('step_size', 1.0)
        feature_grad_eps = feature_guidance.get('grad_eps', 1e-6)
        feature_guidance_mode = feature_guidance.get('mode', 'mean')
        feature_neighborhood_size = feature_guidance.get('neighborhood_size', None)
        feature_w_contact = feature_guidance.get('w_contact', 1.0)
        feature_w_content = feature_guidance.get('w_content', 0.0)

        multi_grad_iters = guidance_params_this_step['multi_gradient_iterations']
        strength_multiplier = guidance_params_this_step['guidance_strength_multiplier']

        # Apply strength multiplier
        if guidance_strength is not None:
            guidance_strength = guidance_strength * strength_multiplier

        # run_guidance_flag = target_point is not None and \
        #                     guidance_strength is not None and \
        #                     decoder is not None
        try:
            _gs_nonzero = (guidance_strength is not None) and (abs(float(guidance_strength)) > 0.0)
        except (TypeError, ValueError):
            _gs_nonzero = False

        run_guidance_flag = (target_point is not None) and _gs_nonzero and (decoder is not None)

        # Check if this is drag-based guidance
        is_drag_guidance = hasattr(self.guidance_strategy, 'name') and \
                           self.guidance_strategy.name.startswith('drag')

        # Convert target_point to numpy array if it's not already (ensure float32 consistency)
        if isinstance(target_point, (list, tuple)):
            target_point = np.array(target_point, dtype=np.float32)
        elif isinstance(target_point, np.ndarray) and target_point.dtype != np.float32:
            target_point = target_point.astype(np.float32)
        if isinstance(target_direction, (list, tuple)):
            target_direction = np.array(target_direction, dtype=np.float32)
        elif isinstance(target_direction, np.ndarray) and target_direction.dtype != np.float32:
            target_direction = target_direction.astype(np.float32)

        loss_occ = None  # Initialize occupancy loss
        voxels_dict = None
        voxels_dict_guided = None
        error_dict = dict()
        loss_dict = dict()
        x_t_input = x_t  # Will be modified if pre-denoising guidance is applied

        # Apply pre-denoising guidance if enabled
        if (self.guidance_mode == "pre_dn" and run_guidance_flag):
            assert not is_drag_guidance, "Drag guidance must use post_dn mode"

            # Apply guidance to the noisy input x_t before denoising
            x_t_input, voxels_dict_guided, loss_dict, error_dict = self._apply_pre_denoising_guidance(
                x_t, t, model, cond, decoder, target_point, guidance_strength,
                target_direction=target_direction, num_gradient_iterations=multi_grad_iters,
                **kwargs)
        elif 'translation' in self.guidance_mode and decoder is not None:
            # Translate the cubic-shape x_t.shape [b,c,x,y,z]
            # translation_vector = np.round(np.array([-0.1, 0, 0]) * x_t.shape[-1]).astype(int)
            if t > 0.95:
                # x_t_input = torch.roll(x_t, shifts=(-2, 0, 0), dims=(2, 3, 4))
                if self.guidance_mode == 'translation_x':
                    x_t_input = torch.roll(x_t, shifts=(2, 0, 0), dims=(2, 3, 4))
                elif self.guidance_mode == 'translation_y':
                    x_t_input = torch.roll(x_t, shifts=(0, 2, 0), dims=(2, 3, 4))
                elif self.guidance_mode == 'translation_z':
                    x_t_input = torch.roll(x_t, shifts=(0, 0, 2), dims=(2, 3, 4))
                print(f"Applying {self.guidance_mode} to x_t at t={t:.2f}")

        # Handle xt-based guidance first (before regular inference)
        if (self.use_xt_guidance and run_guidance_flag):
            # Apply new xt-based guidance methods (both voxel and drag)
            assert isinstance(self.guidance_strategy, ExtendedGuidanceBase), "XT guidance requires ExtendedGuidanceBase"

            # For xt-based methods, multigrad doesn't apply since we're already working on xt
            # But recurrent still applies (multiple xt updates before time progression)
            if multi_grad_iters > 1:
                print(
                    f"Warning: multi_gradient_iterations={multi_grad_iters} ignored for xt-based guidance. Use recurrent_iterations instead.")

            if is_drag_guidance:
                # Handle drag guidance with xt-based methods
                assert 'reference_x_0' in guidance_extras
                print(f"{step_idx=}, {len(guidance_extras['reference_x_0'])=}")

                if self.guidance_mode == 'feature':
                    assert 'reference_x_t' in guidance_extras
                    ref_x_prev = guidance_extras['reference_x_t'][step_idx]
                    pred_v, pred_v_unguided, _, loss_dict, error_dict = \
                        self.guidance_strategy.apply_drag_guidance_extended(
                            x_t_input, t, model, ref_x_prev, guidance_strength,
                            decoder=decoder, mode='feature', cond=cond, t_prev=t_prev,
                            grad_norm_ref=grad_norm_ref, **kwargs
                        )
                elif self.guidance_mode == 'voxel':
                    ss_unguided = guidance_extras['reference_ss_0_laststep']
                    pred_v, pred_v_unguided, _, loss_dict, error_dict = \
                        self.guidance_strategy.apply_drag_guidance_extended(
                            x_t_input, t, model, ss_unguided, guidance_strength,
                            decoder=decoder, mode='voxel', cond=cond,
                            grad_norm_ref=grad_norm_ref, **kwargs
                        )
                else:
                    raise NotImplementedError(
                        f"Drag guidance mode {self.guidance_mode} not supported for xt-based methods.")

                # Convert guided velocity to x_0 for visualization
                # Use the unguided velocity to generate x_0 for visualization,
                # because guided velocity may be off-manifold
                pred_x_0, pred_eps = self._v_to_xstart_eps(x_t=x_t_input, t=t, v=pred_v_unguided)
                ref_x_0 = guidance_extras['reference_x_0'][step_idx]

                # Create drag visualization dict if available
                if hasattr(self.guidance_strategy, '_drag_strategy') and hasattr(self.guidance_strategy._drag_strategy,
                                                                                 '_create_visualization_dict'):
                    voxels_dict = self.guidance_strategy._drag_strategy._create_visualization_dict(
                        decoder, pred_x_0, ref_x_0, target_point
                    )
                else:
                    raise ValueError("Drag visualization dict creation failed.")

            else:
                # Handle regular voxel guidance with xt-based methods
                pred_v, pred_v_unguided, voxels_dict_guided, loss_dict, error_dict = \
                    self.guidance_strategy.apply_guidance_extended(
                        x_t_input, t, model, decoder, target_point,
                        guidance_strength, target_direction, cond=cond,
                        grad_norm_ref=grad_norm_ref, **kwargs
                    )

                # Convert guided velocity to x_0
                pred_x_0, pred_eps = self._v_to_xstart_eps(x_t=x_t_input, t=t, v=pred_v)
                voxels_dict = self.guidance_strategy._create_visualization_dict(
                    decoder, pred_x_0, prefix='guided'
                )

            # Add wis3d visualization if provided
            if wis3d is not None:
                self._add_wis3d_visualization(voxels_dict, wis3d, t)

        else:
            # Original behavior: get model prediction using (potentially guided) input
            if feature_guidance_enabled and feature_layers_aliases:
                if feature_guidance_mode == "contact":
                    # Contact guidance requires drag reference and fixed drag info
                    ref_x_t_list = guidance_extras.get('reference_x_t', None)
                    drag_info_list = getattr(self.guidance_strategy, "fixed_drag_info", None)
                    if ref_x_t_list is None or drag_info_list is None:
                        print("[WARNING] contact feature guidance skipped: missing reference_x_t or fixed_drag_info.")
                        pred_v = self._inference_model(model, x_t_input, t, cond, **kwargs)
                    else:
                        ref_x_t = ref_x_t_list[step_idx]
                        with torch.enable_grad():
                            x_t_guidance = x_t_input.clone().requires_grad_(True)
                            pred_v, feats = run_model_with_feature_taps(
                                model, x_t_guidance, t, cond, feature_layers_aliases, **kwargs
                            )
                            with torch.no_grad():
                                _, ref_feats = run_model_with_feature_taps(
                                    model, ref_x_t, t, cond, feature_layers_aliases, **kwargs
                                )

                            batch_losses = []
                            batch_loss_dict = {}
                            batch_size = x_t_guidance.shape[0]
                            for b in range(batch_size):
                                drag_info = drag_info_list[b] if b < len(drag_info_list) else drag_info_list[0]
                                feats_b = {k: v[b:b + 1] for k, v in feats.items()}
                                ref_feats_b = {k: v[b:b + 1] for k, v in ref_feats.items()}
                                nb_size = feature_neighborhood_size or getattr(self.guidance_strategy,
                                                                               "neighborhood_size", 3)

                                loss_contact, loss_contact_dict = compute_contact_feature_guidance_loss(
                                    feats_b,
                                    ref_feats_b,
                                    drag_info,
                                    neighborhood_size=nb_size,
                                    layer_weights=feature_layer_weights,
                                    w_contact=feature_w_contact,
                                    w_content=feature_w_content,
                                )
                                batch_losses.append(loss_contact)
                                for k, v in loss_contact_dict.items():
                                    batch_loss_dict[k] = batch_loss_dict.get(k, 0.0) + float(v)

                                # --- NEW: feature similarity stats (before) ---
                                stats_before = compute_contact_feature_similarity_stats(
                                    feats_b,
                                    ref_feats_b,
                                    drag_info,
                                    neighborhood_size=nb_size,
                                    layer_weights=feature_layer_weights,
                                    w_contact=feature_w_contact,
                                    w_content=feature_w_content,
                                )
                                for k, v in stats_before.items():
                                    batch_loss_dict[f"feat_sim_before_{k}"] = \
                                        batch_loss_dict.get(f"feat_sim_before_{k}", 0.0) + float(v)

                            if batch_losses:
                                loss_contact = torch.stack(batch_losses).mean()
                                for k in batch_loss_dict:
                                    batch_loss_dict[k] = batch_loss_dict[k] / len(batch_losses)
                            else:
                                loss_contact = torch.tensor(0.0, device=x_t_guidance.device)

                            x_t_guided, grad_norm = apply_feature_guidance_step(
                                x_t_guidance, loss_contact, feature_step_size, feature_grad_eps
                            )
                            batch_loss_dict['feat_grad_norm'] = grad_norm
                            batch_loss_dict['dx_t_norm'] = torch.norm(x_t_guided - x_t_guidance).item()
                            loss_dict.update(batch_loss_dict)
                            x_t_input = x_t_guided.detach()

                            # --- NEW: feature similarity stats (after) ---
                            with torch.no_grad():
                                _, feats_after = run_model_with_feature_taps(
                                    model, x_t_input, t, cond, feature_layers_aliases, **kwargs
                                )
                            stats_after_sum = {}
                            for b in range(batch_size):
                                drag_info = drag_info_list[b] if b < len(drag_info_list) else drag_info_list[0]
                                feats_after_b = {k: v[b:b + 1] for k, v in feats_after.items()}
                                ref_feats_b = {k: v[b:b + 1] for k, v in ref_feats.items()}
                                nb_size = feature_neighborhood_size or getattr(self.guidance_strategy,
                                                                               "neighborhood_size", 3)

                                stats_after = compute_contact_feature_similarity_stats(
                                    feats_after_b,
                                    ref_feats_b,
                                    drag_info,
                                    neighborhood_size=nb_size,
                                    layer_weights=feature_layer_weights,
                                    w_contact=feature_w_contact,
                                    w_content=feature_w_content,
                                )
                                for k, v in stats_after.items():
                                    stats_after_sum[f"feat_sim_after_{k}"] = \
                                        stats_after_sum.get(f"feat_sim_after_{k}", 0.0) + float(v)

                            for k in stats_after_sum:
                                loss_dict[k] = stats_after_sum[k] / max(batch_size, 1)

                            # --- NEW: per-step occupancy before/after (for voxel visualization) ---
                            if decoder is not None:
                                pred_x_0_before, _ = self._v_to_xstart_eps(
                                    x_t=x_t_guidance, t=t, v=pred_v
                                )
                                pred_v_after = self._inference_model(model, x_t_input, t, cond, **kwargs)
                                pred_x_0_after, _ = self._v_to_xstart_eps(
                                    x_t=x_t_input, t=t, v=pred_v_after
                                )

                                with torch.no_grad():
                                    ss_before = decoder(pred_x_0_before)
                                    ss_after = decoder(pred_x_0_after)
                                    res = ss_before.shape[-1]

                                    occupied_before = _find_occupied_voxels(ss_before)
                                    occupied_after = _find_occupied_voxels(ss_after)

                                    voxels_dict_step = {
                                        'target_point': target_point,
                                        'occupied_pred_voxels_world': [],
                                        'occupied_pred_voxels_occ': [],
                                        'slice_pred_voxels_z0': [],
                                        'occupied_guided_voxels_world': [],
                                        'occupied_guided_voxels_occ': [],
                                        'slice_guided_voxels_z0': [],
                                    }

                                    for b in range(ss_before.shape[0]):
                                        # before
                                        if len(occupied_before[b]) > 0:
                                            world_b = _voxel_to_world(occupied_before[b], res)
                                            coord_b = torch.tensor(occupied_before[b], device=ss_before.device,
                                                                   dtype=torch.long)
                                            occ_b = ss_before[b, 0, coord_b[:, 0], coord_b[:, 1], coord_b[:, 2]]
                                            voxels_dict_step['occupied_pred_voxels_world'].append(world_b)
                                            voxels_dict_step['occupied_pred_voxels_occ'].append(occ_b.cpu().numpy())
                                        else:
                                            voxels_dict_step['occupied_pred_voxels_world'].append(
                                                np.array([]).reshape(0, 3))
                                            voxels_dict_step['occupied_pred_voxels_occ'].append(np.array([]))
                                        voxels_dict_step['slice_pred_voxels_z0'].append(
                                            ss_before[b, 0, :, :, res // 2].cpu().numpy()
                                        )

                                        # after
                                        if len(occupied_after[b]) > 0:
                                            world_b = _voxel_to_world(occupied_after[b], res)
                                            coord_b = torch.tensor(occupied_after[b], device=ss_after.device,
                                                                   dtype=torch.long)
                                            occ_b = ss_after[b, 0, coord_b[:, 0], coord_b[:, 1], coord_b[:, 2]]
                                            voxels_dict_step['occupied_guided_voxels_world'].append(world_b)
                                            voxels_dict_step['occupied_guided_voxels_occ'].append(occ_b.cpu().numpy())
                                        else:
                                            voxels_dict_step['occupied_guided_voxels_world'].append(
                                                np.array([]).reshape(0, 3))
                                            voxels_dict_step['occupied_guided_voxels_occ'].append(np.array([]))
                                        voxels_dict_step['slice_guided_voxels_z0'].append(
                                            ss_after[b, 0, :, :, res // 2].cpu().numpy()
                                        )

                                if voxels_dict is None:
                                    voxels_dict = {}
                                voxels_dict.update(voxels_dict_step)
                else:
                    if feature_target_feats is not None and feature_mask_img is not None:
                        with torch.enable_grad():
                            x_t_guidance = x_t_input.clone().requires_grad_(True)
                            pred_v, feats = run_model_with_feature_taps(
                                model, x_t_guidance, t, cond, feature_layers_aliases, **kwargs
                            )
                            loss_feat, loss_feat_dict = compute_feature_guidance_loss(
                                feats, feature_target_feats, feature_mask_img, feature_layer_weights
                            )
                            x_t_guided, grad_norm = apply_feature_guidance_step(
                                x_t_guidance, loss_feat, feature_step_size, feature_grad_eps
                            )
                            loss_feat_dict['feat_grad_norm'] = grad_norm
                            loss_dict.update(loss_feat_dict)
                            x_t_input = x_t_guided.detach()
                    else:
                        print("[WARNING] mean feature guidance skipped: missing target_feats or mask_img.")
                        pred_v = self._inference_model(model, x_t_input, t, cond, **kwargs)
            else:
                pred_v = self._inference_model(model, x_t_input, t, cond, **kwargs)


            pred_v_unguided = pred_v
            pred_x_0, pred_eps = self._v_to_xstart_eps(x_t=x_t_input, t=t, v=pred_v)

            if decoder is not None and not is_drag_guidance:
                voxels_dict = self.guidance_strategy._create_visualization_dict(
                    decoder, pred_x_0)

            if is_drag_guidance and run_guidance_flag:
                assert 'reference_x_0' in guidance_extras
                ref_x_0 = guidance_extras['reference_x_0'][step_idx]
                print(f"{step_idx=}, {len(guidance_extras['reference_x_0'])=}")

                if self.guidance_mode == 'feature':
                    assert 'reference_x_t' in guidance_extras
                    ref_x_prev = guidance_extras['reference_x_t'][step_idx]
                    # For drag guidance, we need to pass reference_x_t
                    pred_x_prev = x_t_input - (t - t_prev) * pred_v_unguided
                    pred_x_prev_guided, loss_dict, error_dict = self._apply_drag_guidance(
                        pred_x_prev, ref_x_prev, guidance_strength,
                        num_gradient_iterations=multi_grad_iters
                    )
                    pred_v = self._xprev_to_v(x_t, t, pred_x_prev_guided, t_prev)
                    voxels_dict = self.guidance_strategy._create_visualization_dict(
                        decoder, pred_x_0, ref_x_0, target_point
                    )
                elif self.guidance_mode == 'voxel':
                    ss_unguided = guidance_extras['reference_ss_0_laststep']
                    pred_x_0_guided, loss_dict, error_dict = self._apply_drag_guidance(
                        pred_x_0, ss_unguided, guidance_strength,
                        num_gradient_iterations=multi_grad_iters, decoder=decoder,
                    )
                    pred_v = self._xstart_to_v(x_t, t, pred_x_0_guided)
                    voxels_dict = self.guidance_strategy._create_visualization_dict(
                        decoder, pred_x_0_guided, ref_x_0, target_point
                    )
                else:
                    raise NotImplementedError(f"Drag guidance mode {self.guidance_mode} not implemented yet.")

            elif (self.guidance_mode == "post_dn" and run_guidance_flag):
                # Convert target_point to numpy array if it's not already

                # Apply voxel guidance to the denoised prediction
                pred_x_0, voxels_dict_guided, loss_dict, error_dict = self._apply_voxel_guidance(
                    pred_x_0, decoder, target_point, guidance_strength,
                    target_direction=target_direction, wis3d=wis3d, t=t,
                    num_gradient_iterations=multi_grad_iters
                )

                # Update pred_v based on guided pred_x_0
                pred_v = self._xstart_to_v(x_t, t, pred_x_0)

        if voxels_dict_guided is not None and voxels_dict is not None:
            voxels_dict.update(voxels_dict_guided)

        return pred_x_0, pred_v_unguided, pred_v, voxels_dict, x_t_input, loss_dict, error_dict

    @torch.no_grad()
    def sample_once_with_recurrence(
            self,
            model,
            x_t,
            t: float,
            t_prev: float,
            cond: Optional[Any] = None,
            guidance_params: Dict = {},
            guidance_extras: Dict = {},
            guidance_params_this_step: Dict = {},
            step_idx: int = 0,
            **kwargs
    ):
        """
        Sample with support for recurrent guidance.

        Recurrent guidance applies guidance to update x_t multiple times at the same timestep
        before proceeding to the next timestep.

        Args:
            model: The model to sample from.
            x_t: The [N x C x ...] tensor of noisy inputs at time t.
            t: The current timestep.
            t_prev: The previous timestep.
            cond: conditional information.
            guidance_params: guidance parameters
            guidance_extras: additional guidance data
            step_idx: current step index
            **kwargs: Additional arguments for model inference.

        Returns:
            a dict containing the following
            - 'pred_x_prev': x_{t-1}.
            - 'pred_x_0': a prediction of x_0.
            - 'voxels_dict': visualization data
            - 'x_t_input': the (potentially modified) input x_t
            - 'recurrent_history': list of all intermediate states if recurrence was used
        """
        x_t_current = x_t
        recurrent_history = []

        # Get initial multi-step parameters (include recurrent iteration 0 for debug)
        kwargs_with_recur = {**kwargs, 'recurrent_iter': 0}
        pred_x_0, pred_v_unguided, pred_v, voxels_dict, x_t_input, loss_dict, error_dict = self._get_model_prediction(
            model, x_t_current, t, cond, guidance_params, guidance_extras, guidance_params_this_step,
            step_idx, t_prev, **kwargs_with_recur)

        recurrent_iters = guidance_params_this_step['recurrent_iterations']

        # Store initial state
        initial_state = {
            'x_t': x_t_current.clone(),
            'pred_x_0': pred_x_0.clone(),
            'pred_v': pred_v.clone(),
            'voxels_dict': deepcopy(voxels_dict) if voxels_dict else None,
            'iteration': 0,
            'loss_dict': loss_dict,
            'error_dict': error_dict,
        }
        recurrent_history.append(initial_state)

        # Apply recurrent guidance iterations
        for recur_iter in range(1, recurrent_iters):
            # For recurrent guidance, we use the guided pred_x_0 to update x_t at the same timestep
            if (self.guidance_mode in ["pre_dn", "post_dn", "voxel", "feature"] and
                    guidance_params.get('guidance_strength') is not None):
                v_by_guidance = pred_v - pred_v_unguided
                x_t_current = x_t_current + v_by_guidance * (t_prev - t)

                # Get new model prediction with updated x_t (include recurrent iteration for debug)
                kwargs_with_recur = {**kwargs, 'recurrent_iter': recur_iter}
                pred_x_0, pred_v_unguided, pred_v, voxels_dict, x_t_input, loss_dict, error_dict = self._get_model_prediction(
                    model, x_t_current, t, cond, guidance_params, guidance_extras,
                    guidance_params_this_step, step_idx, t_prev, **kwargs_with_recur)

                # Store recurrent state
                recurrent_state = {
                    'x_t': x_t_current.clone(),
                    'pred_x_0': pred_x_0.clone(),
                    'pred_v': pred_v.clone(),
                    'voxels_dict': deepcopy(voxels_dict) if voxels_dict else None,
                    'iteration': recur_iter,
                    'loss_dict': loss_dict,
                    'error_dict': error_dict,
                }
                recurrent_history.append(recurrent_state)

        # Final Euler step to get x_{t-1}
        pred_x_prev = x_t_current - (t - t_prev) * pred_v

        result_dict = {
            "pred_x_prev": pred_x_prev,
            "pred_x_0": pred_x_0,
            "voxels_dict": voxels_dict,
            "x_t_input": x_t_input,
            "recurrent_history": recurrent_history,
            "loss_dict": loss_dict,
            "error_dict": error_dict,
        }

        return result_dict

    @torch.no_grad()
    def sample_once_new(
            self,
            model,
            x_t,
            t: float,
            t_prev: float,
            cond: Optional[Any] = None,
            guidance_params: Dict = {},
            guidance_extras: Dict = {},
            step_idx: int = 0,
            **kwargs
    ):
        """
        Sample using the new refactored guidance orchestrator.

        Args:
            model: The model to sample from.
            x_t: The [N x C x ...] tensor of noisy inputs at time t.
            t: The current timestep.
            t_prev: The previous timestep.
            cond: conditional information.
            guidance_params: guidance parameters (old-style dict)
            guidance_extras: additional guidance data (old-style dict)
            step_idx: current step index
            **kwargs: Additional arguments for model inference.

        Returns:
            a dict containing:
            - 'pred_x_prev': x_{t-1}
            - 'pred_x_0': unguided x_0 prediction
            - 'loss_dict': loss information
            - 'error_dict': error metrics
            - 'voxels_dict': voxel visualization data
        """
        # === CONVERSION LAYER: Old-style dicts → Structured dataclasses ===
        from .guidance.core.data_structures import GuidanceInputs, GuidanceContext

        # 1. Create GuidanceInputs from guidance_params
        target_points = guidance_params.get('target_point', None)
        target_directions = guidance_params.get('target_direction', None)

        # Convert to torch.Tensor if needed
        if target_points is not None:
            if isinstance(target_points, (list, tuple)):
                target_points = np.array(target_points)
            if isinstance(target_points, np.ndarray):
                target_points = torch.tensor(
                    target_points, device=x_t.device, dtype=torch.float32
                )

        if target_directions is not None:
            if isinstance(target_directions, (list, tuple)):
                target_directions = np.array(target_directions)
            if isinstance(target_directions, np.ndarray):
                target_directions = torch.tensor(
                    target_directions, device=x_t.device, dtype=torch.float32
                )

        inputs = GuidanceInputs(
            target_points=target_points,
            target_directions=target_directions
        )

        # 2. Extract current step's reference from the full trajectory list
        reference_x_0_list = guidance_extras.get('reference_x_0')
        reference_x_0_current = None
        if reference_x_0_list is not None and step_idx < len(reference_x_0_list):
            reference_x_0_current = reference_x_0_list[step_idx]

        reference_x_t_list = guidance_extras.get('reference_x_t')
        reference_x_t_current = None
        if reference_x_t_list is not None and step_idx < len(reference_x_t_list):
            reference_x_t_current = reference_x_t_list[step_idx]

        # 3. Create GuidanceContext with current step's reference only
        context = GuidanceContext(
            x_t=x_t,
            t=torch.tensor(t, device=x_t.device),
            t_prev=torch.tensor(t_prev, device=x_t.device),
            step_idx=step_idx,
            model=model,
            decoder=guidance_extras.get('decoder'),
            cond=cond,
            feature_extractor=guidance_extras.get('feature_extractor'),
            # Template-specific: Current step only
            reference_x_0=reference_x_0_current,
            reference_x_t=reference_x_t_current,
            reference_ss_0_laststep=guidance_extras.get('reference_ss_0_laststep')
        )

        # === ORCHESTRATOR CALL: Everything behind this uses structured dataclasses ===
        result, intermediates = self.orchestrator.apply_guidance(
            context=context,
            inputs=inputs,
            **kwargs  # Pass through model inference params (neg_cond, etc.)
        )

        # Prepare output for sample_path() compatibility
        out = {
            "pred_x_prev": result.x_t_prev,  # x_t at t_prev
            "pred_x_0": intermediates.x_0_pred,  # Unguided x_0 prediction
            "loss_dict": intermediates.loss_dict,
            "error_dict": intermediates.error_dict or {},
            "x_t_input": x_t  # Original input
        }

        # Extract visualization dict from intermediates
        # source_info contains both intermediate computation info and visualization data
        # (already converted to numpy in the loss strategies)
        if intermediates.extras and 'source_info' in intermediates.extras:
            voxels_dict = intermediates.extras['source_info'] or {}
        else:
            voxels_dict = {}

        # Add raw voxels for debugging if decoder is available
        if guidance_extras.get('decoder') is not None and 'pred_voxels' not in voxels_dict:
            with torch.no_grad():
                voxels = guidance_extras['decoder'](intermediates.x_0_pred)
                voxels_dict["pred_voxels"] = voxels

        out["voxels_dict"] = voxels_dict

        return out

    def sample_once(
            self,
            model,
            x_t,
            t: float,
            t_prev: float,
            cond: Optional[Any] = None,
            guidance_params: Dict = {},
            guidance_extras: Dict = {},
            step_idx: int = 0,
            **kwargs
    ):
        """
        Sample x_{t-1} from the model using Euler method with multi-step guidance support.

        Args:
            model: The model to sample from.
            x_t: The [N x C x ...] tensor of noisy inputs at time t.
            t: The current timestep.
            t_prev: The previous timestep.
            cond: conditional information.
            guidance_params: guidance parameters
            guidance_extras: additional guidance data
            step_idx: current step index
            **kwargs: Additional arguments for model inference.

        Returns:
            a dict containing the following
            - 'pred_x_prev': x_{t-1}.
            - 'pred_x_0': a prediction of x_0.
        """
        # Route to new implementation if enabled
        if self.use_new_guidance:
            return self.sample_once_new(
                model, x_t, t, t_prev, cond, guidance_params, guidance_extras,
                step_idx, **kwargs)

        # Check if we need recurrent guidance
        guidance_params_this_step = self._get_multi_step_params(t, step_idx)

        if guidance_params_this_step['recurrent_iterations'] > 1:
            # Use recurrent guidance
            return self.sample_once_with_recurrence(
                model, x_t, t, t_prev, cond, guidance_params, guidance_extras, guidance_params_this_step,
                step_idx, **kwargs)
        else:
            # Use standard single-step sampling
            pred_x_0, pred_v_unguided, pred_v, voxels_dict, x_t_input, loss_dict, error_dict = self._get_model_prediction(
                model, x_t, t, cond, guidance_params, guidance_extras, guidance_params_this_step,
                step_idx, t_prev, **kwargs)
            pred_x_prev = x_t_input - (t - t_prev) * pred_v
            return {"pred_x_prev": pred_x_prev, "pred_x_0": pred_x_0, "voxels_dict": voxels_dict,
                    "x_t_input": x_t_input,
                    "loss_dict": loss_dict, "error_dict": error_dict}

    def sample_path(self, model, noise, t_pairs, guidance_params: Dict = {}, guidance_extras: Dict = {},
                    cond: Optional[Any] = None, verbose: bool = True, visualize_voxels: bool = False, **kwargs):
        sample = noise
        # For voxel visualization
        voxel_grids = []
        timesteps = []
        ret = {"samples": None, "pred_x_t": [], "pred_x_0": [], "loss_dict": [], "error_dict": []}
        for step_idx, (t, t_prev) in enumerate(tqdm(t_pairs, desc="Sampling", disable=not verbose)):
            out = self.sample_once(model, sample, t, t_prev, cond, guidance_params, guidance_extras,
                                   step_idx=step_idx, **kwargs)
            sample = out["pred_x_prev"]
            ret["pred_x_t"].append(out["pred_x_prev"])
            ret["pred_x_0"].append(out["pred_x_0"])
            ret["loss_dict"].append(out["loss_dict"])
            ret["error_dict"].append(out["error_dict"])

            # Visualize voxels if requested
            if visualize_voxels:
                with torch.no_grad():
                    voxel_grids.append(out["voxels_dict"])
                    timesteps.append(t)
                    # if output_dir:
                    #     self._visualize_voxel_step(out.voxels_dict, step_idx, t, output_dir, voxel_vis_method)

        return ret, out, voxel_grids, timesteps

    @torch.no_grad()
    def sample(
            self,
            model,
            noise,
            guidance_params: Dict = {},
            vis_params: Dict = {},
            log_params: Dict = {},
            guidance_extras: Dict = {},
            cond: Optional[Any] = None,
            steps: int = 50,
            rescale_t: float = 1.0,
            verbose: bool = True,
            **kwargs
    ):
        """
        Generate samples from the model using Euler method.

        Args:
            model: The model to sample from.
            noise: The initial noise tensor.
            cond: conditional information.
            steps: The number of steps to sample.
            rescale_t: The rescale factor for t.
            verbose: If True, show a progress bar.
            **kwargs: Additional arguments for model_inference.

        Returns:
            a dict containing the following
            - 'samples': the model samples.
            - 'pred_x_t': a list of prediction of x_t.
            - 'pred_x_0': a list of prediction of x_0.
            - 'voxel_grids': (optional) list of voxel grids if decoder provided.
        """

        t_seq = np.linspace(1, 0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        t_pairs = list((t_seq[i], t_seq[i + 1]) for i in range(steps))

        output_dir = log_params.get('output_dir', None)
        visualize_voxels = vis_params.get('visualize_voxels', False)
        voxel_vis_method = vis_params.get('voxel_vis_method', 'scatter')
        collate = vis_params.get('collate', True)

        if visualize_voxels and output_dir:
            import os
            os.makedirs(output_dir, exist_ok=True)

        decoder = guidance_extras.get('decoder', None)
        print(f"decoder using in sampling: {decoder}")
        target_point = guidance_params.get('target_point', None)
        # Check if this is drag-based guidance
        if hasattr(self, 'guidance_strategy_name'):
            is_drag_guidance = self.guidance_strategy_name.startswith('drag')
        else:
            is_drag_guidance = hasattr(self.guidance_strategy, 'name') and self.guidance_strategy.name.startswith(
                'drag')
        run_guidance_flag = decoder is not None and target_point is not None

        if is_drag_guidance and run_guidance_flag:
            # sample an unguided path first
            guidance_params_empty = {}  # no target_point and guidance_strength -> no guidance
            guidance_extras_empty = {}  # no decoder -> no visualization or guidance
            ret, _, _, _ = self.sample_path(model, noise, t_pairs,
                                            guidance_params_empty, guidance_extras_empty,
                                            cond, verbose, visualize_voxels, **kwargs)
            # Use the unguided path as reference
            guidance_extras['reference_x_t'] = ret["pred_x_t"]
            guidance_extras['reference_x_0'] = ret["pred_x_0"]
            final_unguided_x0 = ret["pred_x_t"][-1]
            final_unguided_ss = decoder(final_unguided_x0)
            guidance_extras['reference_ss_0_laststep'] = final_unguided_ss

            # Convert target_point to numpy array if needed
            if isinstance(target_point, (list, tuple)):
                target_point = np.array(target_point)

            # Setup template for new vs old guidance system
            if self.use_new_guidance:
                # New guidance system: set template on the loss_strategy
                self._setup_template_guidance(
                    final_unguided_x0, decoder, target_point, self.guidance_mode
                )
            else:
                # Old guidance system
                self.guidance_strategy.set_fixed_source_points(final_unguided_x0, decoder, target_point,
                                                               self.guidance_mode)

            print(f"Fixed source points set for {len(target_point) if target_point.ndim > 1 else 1} target points")

        ret, out, voxel_grids, timesteps = self.sample_path(model, noise, t_pairs,
                                                            guidance_params, guidance_extras,
                                                            cond, verbose, visualize_voxels, **kwargs)

        # main_loss_name = out['loss_dict'].get('main_loss_name', None)
        # if main_loss_name is not None:
        #     obj_name = log_params.get('obj_name')
        #     for loss_name, loss_value in out['loss_dict'].items():
        #         if loss_name == 'main_loss_name':
        #             continue
        #         wandb.log({f'final_{loss_name}/{obj_name}': loss_value}, step=0)

        #     for error_name, error_value in out['error_dict'].items():
        #         wandb.log({f'final_{error_name}/{obj_name}': error_value}, step=0)

        #     wandb.log({f'final_loss_total/{obj_name}': out['loss_dict'][main_loss_name]}, step=0)

        # if out["loss_occ"] is not None:
        #     obj_name = log_params.get('obj_name')
        #     wandb.log({f'loss_occ/{obj_name}': out["loss_occ"]}, step=0)
        #     ret['loss_occ'] = out["loss_occ"]

        ret["samples"] = out["pred_x_prev"]

        if visualize_voxels:
            # Save voxel data if requested
            save_voxel_data = vis_params.get('save_voxel_data', True)
            if save_voxel_data and output_dir and voxel_grids:
                # Create metadata for the experiment
                metadata = {
                    'guidance_strategy': self.guidance_strategy_name \
                        if hasattr(self, 'guidance_strategy_name') \
                        else getattr(self.guidance_strategy, 'name', 'unknown'),
                    'guidance_mode': self.guidance_mode,
                    'pre_denoising_mode': self.pre_denoising_mode,
                    'num_timesteps': len(timesteps),
                    'timestep_range': [min(timesteps), max(timesteps)],
                    'log_params': log_params,
                }

                # Save using new visualizer if available
                if self.use_new_visualizer and self.voxel_visualizer:
                    voxel_data_path = f"{output_dir}/voxel_data.pkl"
                    self.voxel_visualizer.save_voxel_data(
                        voxel_grids, timesteps, voxel_data_path, metadata
                    )

            # Create visualizations
            if collate and output_dir:
                # Use new visualizer if available and requested
                use_new_vis = vis_params.get('use_new_visualizer', self.use_new_visualizer)
                wandb_vis_fmt = vis_params.get('wandb_vis_fmt', 'png')  # 'png' or 'html'
                file_vis_fmt = vis_params.get('file_vis_fmt', 'png')  # 'png' or 'html'

                if use_new_vis and self.voxel_visualizer:
                    if not (wandb_vis_fmt == 'none' and file_vis_fmt == 'none'):
                        # Use new visualization system
                        collate_path = f"{output_dir}/collated"
                        self.voxel_visualizer.create_progression_visualization(
                            voxel_grids, timesteps,
                            save_path=collate_path,
                            file_vis_fmt=file_vis_fmt,
                            wandb_vis_fmt=wandb_vis_fmt,
                            log_params=log_params,
                            guidance_strategy_name=getattr(self.guidance_strategy, 'name', None) \
                                if hasattr(self, 'guidance_strategy') else self.guidance_strategy_name,
                            guidance_mode=self.guidance_mode,
                        )
                else:
                    # Use legacy visualization system
                    Warning.warn("Using legacy voxel visualization system. ")
                    collate_path = f"{output_dir}/collated"
                    self._create_voxel_progression_collate(voxel_grids, timesteps, collate_path, voxel_vis_method,
                                                           mode='png',
                                                           log_params=log_params)

        return ret


class FlowEulerCfgSampler(ClassifierFreeGuidanceSamplerMixin, FlowEulerSampler):
    """
    Generate samples from a flow-matching model using Euler sampling with classifier-free guidance.
    """

    @torch.no_grad()
    def sample(
            self,
            model,
            noise,
            cond,
            neg_cond,
            steps: int = 50,
            rescale_t: float = 1.0,
            cfg_strength: float = 3.0,
            verbose: bool = True,
            **kwargs
    ):
        """
        Generate samples from the model using Euler method.

        Args:
            model: The model to sample from.
            noise: The initial noise tensor.
            cond: conditional information.
            neg_cond: negative conditional information.
            steps: The number of steps to sample.
            rescale_t: The rescale factor for t.
            cfg_strength: The strength of classifier-free guidance.
            verbose: If True, show a progress bar.
            **kwargs: Additional arguments for model_inference.

        Returns:
            a dict containing the following
            - 'samples': the model samples.
            - 'pred_x_t': a list of prediction of x_t.
            - 'pred_x_0': a list of prediction of x_0.
        """
        return super().sample(model, noise, cond=cond, steps=steps, rescale_t=rescale_t, verbose=verbose,
                              neg_cond=neg_cond, cfg_strength=cfg_strength, **kwargs)


class FlowEulerGuidanceIntervalSampler(GuidanceIntervalSamplerMixin, FlowEulerSampler):
    """
    Generate samples from a flow-matching model using Euler sampling with classifier-free guidance and interval.
    """

    @torch.no_grad()
    def sample(
            self,
            model,
            noise,
            cond,
            neg_cond,
            steps: int = 50,
            rescale_t: float = 1.0,
            cfg_strength: float = 3.0,
            cfg_interval: Tuple[float, float] = (0.0, 1.0),
            verbose: bool = True,
            **kwargs
    ):
        """
        Generate samples from the model using Euler method.

        Args:
            model: The model to sample from.
            noise: The initial noise tensor.
            cond: conditional information.
            neg_cond: negative conditional information.
            steps: The number of steps to sample.
            rescale_t: The rescale factor for t.
            cfg_strength: The strength of classifier-free guidance.
            cfg_interval: The interval for classifier-free guidance.
            verbose: If True, show a progress bar.
            **kwargs: Additional arguments for model_inference.

        Returns:
            a dict containing the following
            - 'samples': the model samples.
            - 'pred_x_t': a list of prediction of x_t.
            - 'pred_x_0': a list of prediction of x_0.
        """
        return super().sample(model, noise, cond=cond, steps=steps, rescale_t=rescale_t, verbose=verbose,
                              neg_cond=neg_cond, cfg_strength=cfg_strength, cfg_interval=cfg_interval, **kwargs)
