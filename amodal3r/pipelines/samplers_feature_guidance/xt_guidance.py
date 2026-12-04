"""
Extended guidance interface supporting both x0-based and xt-based guidance methods.

This module implements 5 new guidance approaches that compute gradients with respect to x_t 
rather than x_0, as described in recent diffusion guidance literature.
"""

import torch
import numpy as np
from typing import Optional, Dict, List, Any, Tuple
from abc import ABC, abstractmethod
from enum import Enum

from tqdm import tqdm

from .voxel_guidance import VoxelGuidanceBase, _world_to_voxel, _find_occupied_voxels
from .drag_guidance import DragGuidance


class GuidanceMode(Enum):
    """Enum for different guidance computation modes."""
    X0_BASED = "x0_based"  # Original: gradient w.r.t x0hat
    XT_DIRECT = "xt_direct"  # Method 1: direct gradient w.r.t xt
    XT_PRINCIPLED = "xt_principled"  # Method 2: principled lambda weighting
    XT_LGD = "xt_lgd"  # Method 3: loss-guided diffusion
    XT_SAMPLING = "xt_sampling"  # Method 4: sample velocity aggregation
    XT_SAMPLING_JACOBIAN = "xt_sampling_jacobian"  # Method 5: sample velocity aggregation with Jacobian


class ExtendedGuidanceBase(VoxelGuidanceBase):
    """Extended base class supporting both x0-based and xt-based guidance."""
    
    def __init__(self, name: str, guidance_mode: GuidanceMode = GuidanceMode.X0_BASED):
        super().__init__(name)
        self.guidance_mode = guidance_mode
        
        # Parameters for new methods
        self.num_samples = 10  # For sampling-based methods (3, 4, 5)
        self.max_lambda = 100.0  # Maximum lambda value to prevent explosion at t->1
        self.jacobian_reg = 1e-4  # Regularization for Jacobian-based covariance
    
    def set_guidance_params(self, **kwargs):
        """Set parameters for guidance computation."""
        if 'num_samples' in kwargs:
            self.num_samples = kwargs['num_samples']
        if 'max_lambda' in kwargs:
            self.max_lambda = kwargs['max_lambda']
        if 'jacobian_reg' in kwargs:
            self.jacobian_reg = kwargs['jacobian_reg']
    
    def apply_guidance_extended(self, 
                              x_t: torch.Tensor,
                              t: float,
                              model: torch.nn.Module,
                              decoder,
                              target_point: np.ndarray,
                              guidance_strength: float, 
                              target_direction: Optional[np.ndarray] = None,
                              cond: Optional[torch.Tensor] = None,
                              grad_norm_ref: str = 'x0',
                              **kwargs) -> Tuple[torch.Tensor, torch.Tensor, Dict, Dict, Dict]:
        """Apply guidance using the specified method.
        
        Args:
            x_t: current noisy input x_t
            t: current timestep
            model: flow model for inference
            decoder: decoder function
            target_point: target point(s) in world coordinates
            guidance_strength: strength of guidance
            target_direction: optional direction vectors
            
        Returns:
            (guided_pred_v, pred_v_unguided, voxels_dict, loss_dict, error_dict)
        """
        # Create unified loss computation arguments
        loss_args = {
            'target_point': target_point,
            'target_direction': target_direction,
            'decoder': decoder,
            'grad_norm_ref': grad_norm_ref,
        }
        # # Add any additional arguments passed through kwargs
        # loss_args.update(kwargs)
        
        if self.guidance_mode == GuidanceMode.X0_BASED:
            # Use original x0-based method - need to do inference first
            pred_v_unguided = self._inference_model(model, x_t, t, cond, **kwargs)
            pred_x_0_unguided, _ = self._v_to_xstart_eps(x_t, t, pred_v_unguided)
            
            guided_pred_x_0, voxels_dict, loss_dict, error_dict = self.apply_guidance(
                pred_x_0_unguided, decoder, target_point, guidance_strength, target_direction, **kwargs
            )
            # Compute velocity from guided x_0
            guided_pred_v = self._xstart_to_v(x_t, t, guided_pred_x_0)
            return guided_pred_v, pred_v_unguided, voxels_dict, loss_dict, error_dict
        
        else:
            # Use new xt-based methods with unified interface
            return self._apply_xt_based_guidance(
                x_t, t, model, guidance_strength, loss_args, cond, **kwargs
            )
    
    def apply_drag_guidance_extended(self,
                                   x_t: torch.Tensor,
                                   t: float,
                                   model: torch.nn.Module,
                                   ref_x: torch.Tensor,
                                   guidance_strength: float,
                                   decoder=None,
                                   mode: str = 'feature',
                                   cond: Optional[torch.Tensor] = None,
                                   grad_norm_ref: str = 'x0',
                                   **kwargs) -> Tuple[torch.Tensor, torch.Tensor, Dict, Dict, Dict]:
        """Apply drag-based guidance using the specified xt-based method.
        
        Args:
            x_t: current noisy input x_t
            t: current timestep
            model: flow model for inference
            ref_x: reference x (could be ref_x_prev for feature mode or ref_ss for voxel mode)
            guidance_strength: strength of guidance
            decoder: decoder function (required for voxel mode)
            mode: 'feature' or 'voxel' mode
            
        Returns:
            (guided_pred_v, pred_v_unguided, voxels_dict, loss_dict, error_dict)
        """
        # Create unified loss computation arguments for drag guidance
        loss_args = {
            'ref_x': ref_x,
            'decoder': decoder,
            'mode': mode,
            'guidance_type': 'drag',  # Flag to indicate drag guidance
            'grad_norm_ref': grad_norm_ref,
        }
        # # Add any additional arguments passed through kwargs
        # loss_args.update(kwargs)
        
        if self.guidance_mode == GuidanceMode.X0_BASED:
            # Use original drag guidance method
            pred_v_unguided = self._inference_model(model, x_t, t, cond, **kwargs)
            if mode == 'feature':
                pred_x_prev = x_t - (t - kwargs['t_prev']) * pred_v_unguided
                guided_pred_x_prev, loss_dict, error_dict = self._apply_original_drag_guidance(
                    pred_x_prev, ref_x, guidance_strength, mode=mode, **kwargs
                )
                guided_pred_v = self._xprev_to_v(x_t, t, guided_pred_x_prev, kwargs['t_prev'])
            else:  # voxel mode
                pred_x_0, _ = self._v_to_xstart_eps(x_t, t, pred_v_unguided)
                guided_pred_x_0, loss_dict, error_dict = self._apply_original_drag_guidance(
                    pred_x_0, ref_x, guidance_strength, decoder=decoder, mode=mode, **kwargs
                )
                guided_pred_v = self._xstart_to_v(x_t, t, guided_pred_x_0)
            
            voxels_dict = {}  # Drag guidance handles visualization separately
            return guided_pred_v, pred_v_unguided, voxels_dict, loss_dict, error_dict
        
        else:
            # Use unified xt-based methods for drag guidance
            return self._apply_xt_based_guidance(
                x_t, t, model, guidance_strength, loss_args, cond, **kwargs
            )
    
    def _apply_xt_based_guidance(self,
                               x_t: torch.Tensor, 
                               t: float,
                               model: torch.nn.Module,
                               guidance_strength: float,
                               loss_args: Dict,
                               cond: Optional[torch.Tensor] = None,
                               **kwargs) -> Tuple[torch.Tensor, torch.Tensor, Dict, Dict, Dict]:
        """Apply xt-based guidance methods with unified interface for voxel and drag guidance."""
        
        if self.guidance_mode == GuidanceMode.XT_DIRECT:
            return self._method_1_direct_gradient(
                x_t, t, model, guidance_strength, loss_args, cond, **kwargs
            )
        
        elif self.guidance_mode == GuidanceMode.XT_PRINCIPLED:
            return self._method_2_principled_weighting(
                x_t, t, model, guidance_strength, loss_args, cond, **kwargs
            )
        
        elif self.guidance_mode == GuidanceMode.XT_LGD:
            return self._method_3_loss_guided_diffusion(
                x_t, t, model, guidance_strength, loss_args, cond, **kwargs
            )
        
        elif self.guidance_mode == GuidanceMode.XT_SAMPLING:
            return self._method_4_sample_velocity_aggregation(
                x_t, t, model, guidance_strength, loss_args, cond, **kwargs
            )
        
        elif self.guidance_mode == GuidanceMode.XT_SAMPLING_JACOBIAN:
            return self._method_5_sample_velocity_aggregation_jacobian(
                x_t, t, model, guidance_strength, loss_args, cond, **kwargs
            )
        
        else:
            raise ValueError(f"Unknown guidance mode: {self.guidance_mode}")
    
    def _compute_unified_loss(self, pred_output, loss_args, enable_grad=True, **kwargs):
        """Unified loss computation for both voxel and drag guidance.
        
        Args:
            pred_output: The prediction (x0 for voxel mode, x_prev for drag feature mode)
            loss_args: Dictionary containing guidance-specific arguments
        """
        if loss_args.get('guidance_type') == 'drag':
            # Drag guidance mode - explicitly unpack arguments
            ref_x = loss_args['ref_x']
            decoder = loss_args['decoder']
            mode = loss_args.get('mode', 'voxel')

            return self._compute_drag_loss(
                pred_output, ref_x,
                decoder=decoder, mode=mode, enable_grad=enable_grad,
                **kwargs
            )

        else:
            # Voxel guidance mode - explicitly unpack arguments
            decoder = loss_args['decoder']
            target_point = loss_args['target_point']
            target_direction = loss_args.get('target_direction')
            
            return self._compute_guidance_loss(pred_output, decoder, target_point, target_direction)
    
    def _method_1_direct_gradient(self, x_t, t, model, guidance_strength, loss_args, cond, **kwargs):
        """Method 1: Direct gradient ∇_{xt}L(x0hat) with aggressive VRAM optimizations."""
        
        enable_grad = guidance_strength != 0
        # Check available memory and potentially use CPU offloading for large tensors
        device = x_t.device
        # Monitor memory usage
        if hasattr(torch.cuda, 'memory_allocated'):
            memory_used = torch.cuda.memory_allocated(device) / 1024**3  # GB
            memory_total = torch.cuda.get_device_properties(device).total_memory / 1024**3  # GB
            memory_ratio = memory_used / memory_total
            print(f"VRAM usage before Method 1: {memory_used:.2f}/{memory_total:.2f} GB ({memory_ratio:.1%})")
        
        # Enable gradient on x_t
        x_t_guided = x_t.clone().requires_grad_(enable_grad)
        
        with torch.set_grad_enabled(enable_grad):
            # Get predictions from x_t using flow model (this calls the parent's optimized _inference_model)
            # The parent's _inference_model already handles mixed precision, so we don't need additional autocast here
            pred_v_unguided = self._inference_model(model, x_t_guided, t, cond, **kwargs)
            
            # Convert to appropriate prediction format for sampling
            if loss_args.get('guidance_type') == 'drag' and loss_args.get('mode') == 'feature':
                t_prev = kwargs['t_prev']
                base_pred = x_t_guided - (t - t_prev) * pred_v_unguided
                # base_pred is x_pred
            else:  # drag guidance voxel mode or voxel guidance
                base_pred, _ = self._v_to_xstart_eps(x_t_guided, t, pred_v_unguided)
                # base_pred is x_0
            
            # Monitor memory after forward pass
            if hasattr(torch.cuda, 'memory_allocated'):
                memory_used_after_forward = torch.cuda.memory_allocated(device) / 1024**3
                print(f"VRAM usage after forward pass: {memory_used_after_forward:.2f} GB")
            
            # Compute loss using unified function - keep same precision as base_pred
            loss, voxels_dict, loss_dict, error_dict = self._compute_unified_loss(
                base_pred, loss_args,
                enable_grad=enable_grad,
                model=model,
                cond=cond,
                **kwargs
            )

        pred_v_detached = pred_v_unguided.detach()
        guided_pred_v = pred_v_detached.clone()
        if enable_grad:
            grad_outputs = torch.autograd.grad(
                loss, base_pred, 
                retain_graph=True,
                create_graph=False,)
            grad_x0 = grad_outputs[0] #if grad_outputs[0] is not None else torch.zeros_like(base_pred)
            # print(grad_x0.shape, grad_x0.abs().mean(), (grad_x0**2).mean().sqrt(), grad_x0.max(), grad_x0.min())

            grad_outputs = torch.autograd.grad(
                loss, x_t_guided, 
                retain_graph=False, 
                create_graph=False, 
            )
            grad_xt = grad_outputs[0] #if grad_outputs[0] is not None else torch.zeros_like(x_t)
            # print(grad_xt.shape, grad_xt.abs().mean(), (grad_xt**2).mean().sqrt(), grad_xt.max(), grad_xt.min())
            # grad_v_t_x0 = grad_x0 - grad_xt
            # print('diff', grad_v_t_x0.shape, grad_v_t_x0.abs().mean(), (grad_v_t_x0**2).mean().sqrt(), grad_v_t_x0.max(), grad_v_t_x0.min())

            # if loss_args.get('guidance_type') == 'drag' and loss_args.get('mode') == 'voxel':
            
            grad_x0_l2 = (grad_x0**2).mean().sqrt()
            grad_xt_l2 = (grad_xt**2).mean().sqrt()
            grad_diff_l2 = ((grad_x0 - grad_xt)**2).mean().sqrt()
            grad_norm_ref = loss_args.get('grad_norm_ref')
            if grad_norm_ref == 'x0':
                scale_factor = grad_x0_l2 / (grad_xt_l2 + 1e-5) * 10
            elif grad_norm_ref == 'const':
                scale_factor = 0.06 / (grad_xt_l2 + 1e-5) * 10
            elif grad_norm_ref == 'none':
                scale_factor = 1.0
            else:
                raise ValueError(f"Unknown grad_norm_ref: {grad_norm_ref}")
            # scale_factor = grad_x0_l2 / (grad_xt_l2 + 1e-5) * 10
            # scale_factor = 0.06 / (grad_xt_l2 + 1e-5) * 10
            loss_dict.update({"l2_grad_x0": grad_x0_l2.item(), 
                            "l2_grad_xt": grad_xt_l2.item(), 
                            "l2_grad_diff": grad_diff_l2.item(), 
                            "l2_grad_scale_factor": scale_factor.item() if isinstance(scale_factor, torch.Tensor) else scale_factor})
            
            grad_xt = grad_xt * scale_factor
                
            # Apply guidance to velocity: pred_v = pred_v_unguided + guidance_strength * grad
            guided_pred_v = pred_v_detached + guidance_strength * grad_xt

        return guided_pred_v, pred_v_detached, voxels_dict, loss_dict, error_dict
    
    def _method_2_principled_weighting(self, x_t, t, model, guidance_strength, loss_args, cond, **kwargs):
        """Method 2: Principled lambda weighting with lambda = t/(1-t)."""
        # Compute principled weighting factor
        lambda_weight = min(t / (1 - t + 1e-8), self.max_lambda)
        
        # Use Method 1 but with principled weighting instead of guidance_strength
        return self._method_1_direct_gradient(
            x_t, t, model, lambda_weight, loss_args, cond, **kwargs
        )

    def _method_3_loss_guided_diffusion(self, x_t, t, model, guidance_strength, loss_args, cond, **kwargs):
        """Method 3: Loss-guided diffusion with log-sum-exp aggregation."""
        # Compute sampling noise level: rt = t/sqrt(1+t^2)
        rt = t / np.sqrt(1 + t**2)
        
        # Enable gradient on x_t
        x_t_guided = x_t.clone().requires_grad_(True)
        
        with torch.enable_grad():
            # Get predictions from x_t using flow model (single inference)
            pred_v_unguided = self._inference_model(model, x_t_guided, t, cond, **kwargs)
            
            # Convert to appropriate prediction format for sampling
            if loss_args.get('guidance_type') == 'drag' and loss_args.get('mode') == 'feature':
                t_prev = kwargs['t_prev']
                base_pred = x_t_guided - (t - t_prev) * pred_v_unguided
                # base_pred is x_pred
            else:  # drag guidance voxel mode or voxel guidance
                base_pred, _ = self._v_to_xstart_eps(x_t_guided, t, pred_v_unguided)
                # base_pred is x_0
            
            # Sample multiple predictions around base prediction
            noise_samples = torch.randn(self.num_samples, *base_pred.shape, 
                                      device=base_pred.device) * rt
            noise_samples[0] = torch.zeros_like(base_pred)

            # Compute losses for all samples using unified function
            sample_losses = []
            all_voxels_dicts = []
            all_loss_dicts = []
            all_error_dicts = []
            
            for i in range(self.num_samples):
                sample_pred = base_pred + noise_samples[i]
                loss_i, voxels_dict_i, loss_dict_i, error_dict_i = self._compute_unified_loss(
                    sample_pred, loss_args, **kwargs
                )
                sample_losses.append(loss_i)
                if i == 0:  # Use first sample for visualization
                    all_voxels_dicts.append(voxels_dict_i)
                    all_loss_dicts.append(loss_dict_i)
                    all_error_dicts.append(error_dict_i)

            # Aggregate using log-sum-exp: L = log(1/n * sum(exp(-L_i)))
            loss_tensor = torch.stack(sample_losses)
            aggregated_loss = -torch.logsumexp(-loss_tensor, dim=0) + np.log(self.num_samples)
        
        # Compute gradient and apply guidance
        if isinstance(aggregated_loss, torch.Tensor) and aggregated_loss.requires_grad:
            grad_xt = torch.autograd.grad(aggregated_loss, x_t_guided, retain_graph=False)[0]
        else:
            grad_xt = torch.zeros_like(x_t)
            
        guided_pred_v = pred_v_unguided.detach() + guidance_strength * grad_xt
        
        # Create combined visualization and loss dictionaries
        voxels_dict = all_voxels_dicts[0] if all_voxels_dicts else {}
        loss_dict = all_loss_dicts[0] if all_loss_dicts else {}
        error_dict = all_error_dicts[0] if all_error_dicts else {}

        loss_dict.update({"loss_aggregated": aggregated_loss.item() if isinstance(aggregated_loss, torch.Tensor) else aggregated_loss})

        return guided_pred_v, pred_v_unguided.detach(), voxels_dict, loss_dict, error_dict
    
    def _method_4_sample_velocity_aggregation(self, x_t, t, model, guidance_strength, loss_args, cond, **kwargs):
        """Method 4: Sample velocity aggregation without backpropagation."""
        return self._sample_velocity_aggregation_core(
            x_t, t, model, guidance_strength, loss_args, cond=cond, use_jacobian=False, **kwargs
        )

    def _method_5_sample_velocity_aggregation_jacobian(self, x_t, t, model, guidance_strength, loss_args, cond, **kwargs):
        """Method 5: Sample velocity aggregation with Jacobian-based covariance matrix."""
        return self._sample_velocity_aggregation_core(
            x_t, t, model, guidance_strength, loss_args, cond=cond, use_jacobian=True, **kwargs
        )
    
    def _sample_velocity_aggregation_core(self, x_t, t, model, guidance_strength, loss_args, cond, use_jacobian=False, **kwargs):
        """Shared core implementation for sample velocity aggregation methods (4 and 5)."""
        # Get original prediction (no gradient needed)
        with torch.no_grad():
            pred_v_unguided = self._inference_model(model, x_t, t, cond, **kwargs)

            # Convert to appropriate prediction format for sampling
            if loss_args.get('guidance_type') == 'drag' and loss_args.get('mode') == 'feature':
                t_prev = kwargs['t_prev']
                base_pred = x_t - (t - t_prev) * pred_v_unguided
                # base_pred is x_pred
            else:  # drag guidance voxel mode or voxel guidance
                base_pred, _ = self._v_to_xstart_eps(x_t, t, pred_v_unguided)
                # base_pred is x_0
            
            # Compute noise scaling
            if use_jacobian:
                # For Method 5: Jacobian-based covariance
                # For computational efficiency, approximate Jacobian using flow matching property:
                # d(pred)/d(xt) ≈ 1/(1-t) * I (for x0) or similar scaling for x_prev
                jacobian_approx = 1.0 / (1 - t + 1e-8)
                # Compute covariance: Sigma_t = t^2/(1-t) * Jacobian
                covariance_scale = (t**2) / (1 - t + 1e-8) * jacobian_approx
                covariance_scale = max(covariance_scale, self.jacobian_reg)  # Regularization
                noise_scale = np.sqrt(covariance_scale)
            else:
                # For Method 4: Standard sampling noise level
                noise_scale = t / np.sqrt(1 + t**2)
            
            # Sample multiple predictions around base prediction
            noise_samples = torch.randn(self.num_samples, *base_pred.shape,
                                      device=base_pred.device) * noise_scale
            noise_samples[0] = torch.zeros_like(base_pred)

            # Compute losses and velocities for all samples
            sample_losses = []
            sample_velocities = []
            all_voxels_dicts = []
            all_loss_dicts = []
            all_error_dicts = []

            for i in tqdm(range(self.num_samples)):
                sample_pred = base_pred + noise_samples[i]
                
                # Compute loss for this sample using unified function
                loss_i, voxels_dict_i, loss_dict_i, error_dict_i = self._compute_unified_loss(
                    sample_pred, loss_args, enable_grad=False, **kwargs
                )
                sample_losses.append(loss_i)
                
                # Compute velocity for this sample
                if loss_args.get('guidance_type') == 'drag' and loss_args.get('mode') == 'feature':
                    # For drag feature mode, convert x_prev to velocity
                    v_sample = self._xprev_to_v(x_t, t, sample_pred, kwargs['t_prev'])
                else:
                    # For voxel mode (both drag and voxel), convert x_0 to velocity
                    v_sample = self._xstart_to_v(x_t, t, sample_pred)
                sample_velocities.append(v_sample)
                
                if i == 0:
                    all_voxels_dicts.append(voxels_dict_i)
                    all_loss_dicts.append(loss_dict_i)
                    all_error_dicts.append(error_dict_i)

            # Convert to tensors
            loss_tensor = torch.stack([l if isinstance(l, torch.Tensor) else torch.tensor(l) 
                                     for l in sample_losses])
            velocity_tensor = torch.stack(sample_velocities)
            
            # Compute LGD weights: exp(-L_i)/Z_t - 1
            weights = torch.softmax(-loss_tensor, dim=0) * self.num_samples  # This gives exp(-L_i)/Z_t
            weights = weights - 1.0 #/ self.num_samples  # Subtract uniform weight
            
            # # Apply weights to velocities
            # if use_jacobian:
            #     # Apply weights to velocity differences (original approach)
            velocity_guidance = torch.sum(weights.view(-1, 1, 1, 1, 1, 1) *
                                        (velocity_tensor - pred_v_unguided.unsqueeze(0)), dim=0)
            guided_pred_v = pred_v_unguided + guidance_strength * velocity_guidance
            # else:
            #     Direct weighted velocity aggregation (user's corrected approach)
            # guided_pred_v = torch.sum(weights.view(-1, 1, 1, 1, 1, 1) *
            #                             velocity_tensor, dim=0)
            print(f"{guidance_strength=}, {weights.max()=}, {weights.min()=}, {weights.mean()=}, {weights.abs().mean()=}")
            print(f"{velocity_guidance.max()=}, {velocity_guidance.min()=}, {velocity_guidance.mean()=}, {velocity_guidance.abs().mean()=}")
            print(f"{guided_pred_v.max()=}, {guided_pred_v.min()=}, {guided_pred_v.mean()=}, {guided_pred_v.abs().mean()=}")
            print(f"{pred_v_unguided.max()=}, {pred_v_unguided.min()=}, {pred_v_unguided.mean()=}, {pred_v_unguided.abs().mean()=}")

        voxels_dict = all_voxels_dicts[0] if all_voxels_dicts else {}
        loss_dict = all_loss_dicts[0] if all_loss_dicts else {}
        error_dict = all_error_dicts[0] if all_error_dicts else {}
        loss_name = "loss_lgd_jacobian" if use_jacobian else "loss_lgd"
        loss_dict.update({loss_name: torch.mean(loss_tensor).item()})

        return guided_pred_v, pred_v_unguided, voxels_dict, loss_dict, error_dict
    
    def _compute_guidance_loss(self, pred_x_0, decoder, target_point, target_direction):
        """Compute guidance loss using the same logic as original apply_guidance."""
        # Decode to get occupancy
        ss = decoder(pred_x_0)
        
        # Convert target points to voxel coordinates
        target_voxels = _world_to_voxel(target_point, resolution=ss.shape[-1])
        
        # Convert target direction if provided
        target_direction_voxel = None
        if target_direction is not None:
            target_direction_voxel = np.array(target_direction, dtype=np.float32)
            if target_direction_voxel.ndim == 1:
                target_direction_voxel = target_direction_voxel.reshape(1, -1)
            norms = np.linalg.norm(target_direction_voxel, axis=1, keepdims=True)
            target_direction_voxel = target_direction_voxel / (norms + 1e-8)
        
        batch_size = ss.shape[0]
        total_loss = 0.0
        total_main_loss = 0.0
        total_opposite_loss = 0.0
        all_guidance_info = []
        
        # Find occupied voxels
        all_occupied_coords = _find_occupied_voxels(ss)
        
        for b in range(batch_size):
            guidance_info = self.compute_guidance_voxels(
                ss, target_voxels, b, all_occupied_coords, target_direction_voxel
            )
            all_guidance_info.append(guidance_info)
            
            guidance_voxels = guidance_info.get('guidance_voxels', [])
            opposite_guidance_voxels = guidance_info.get('opposite_guidance_voxels', [])
            w_pos = getattr(self, 'w_pos', 1.0)
            w_neg = getattr(self, 'w_neg', 1.0)
            
            batch_loss = 0.0
            
            # Main guidance loss
            if len(guidance_voxels) > 0 and w_pos > 0:
                guidance_voxels_tensor = torch.tensor(
                    guidance_voxels, device=ss.device, dtype=torch.long
                )
                guidance_occupancy = ss[b, 0, 
                                      guidance_voxels_tensor[:, 0],
                                      guidance_voxels_tensor[:, 1],
                                      guidance_voxels_tensor[:, 2]]
                
                guidance_occupancy = torch.clamp_max(guidance_occupancy, max=1.0)
                main_loss = torch.mean((guidance_occupancy - 1)**2) * 0.0001 * len(guidance_voxels)
                total_main_loss += main_loss
                batch_loss += main_loss * w_pos
            
            # Opposite guidance loss
            if len(opposite_guidance_voxels) > 0 and w_neg > 0:
                opposite_voxels_tensor = torch.tensor(
                    opposite_guidance_voxels, device=ss.device, dtype=torch.long
                )
                opposite_occupancy = ss[b, 0,
                                      opposite_voxels_tensor[:, 0],
                                      opposite_voxels_tensor[:, 1],
                                      opposite_voxels_tensor[:, 2]]
                
                opposite_occupancy = torch.clamp_min(opposite_occupancy, min=-1.0)
                opposite_loss = torch.mean((opposite_occupancy + 1)**2) * 0.0001 * len(opposite_guidance_voxels)
                total_opposite_loss += opposite_loss
                batch_loss += opposite_loss * w_neg
            
            total_loss += batch_loss
        
        occupancy_loss = total_loss / batch_size
        main_loss = total_main_loss / batch_size
        opposite_loss = total_opposite_loss / batch_size
        
        # Create visualization dict
        voxels_dict = self._create_visualization_dict(decoder, pred_x_0, all_guidance_info, target_point, prefix='pred')
        
        loss_dict = {
            "loss_occ": occupancy_loss.item() if isinstance(occupancy_loss, torch.Tensor) else occupancy_loss,
            "loss_convex": main_loss.item() if isinstance(main_loss, torch.Tensor) else main_loss,
            "loss_opposite": opposite_loss.item() if isinstance(opposite_loss, torch.Tensor) else opposite_loss,
            "main_loss_name": "loss_occ",
        }
        
        print(f"{self.name} guidance loss: {occupancy_loss.item():.4f}, {main_loss=:.4f}, {opposite_loss=:.4f}, {len(guidance_voxels)=}, {len(opposite_guidance_voxels)=}")

        # Compute error metrics
        total_distance_sum, nearest_distances, nearest_voxels = self._compute_nearest_dist_error(ss, all_guidance_info)
        total_occupancy_loss, occupancy_losses, ray_coords_list = self._compute_contact_occupancy_error(ss, all_guidance_info)
        
        error_dict = {
            'error_nn_distance': total_distance_sum,
            'error_occupancy': total_occupancy_loss,
            'error_contact': total_distance_sum + total_occupancy_loss,
        }
        print("error_dict:", {k: f"{v:.4f}" for k, v in error_dict.items()})
        
        return occupancy_loss, voxels_dict, loss_dict, error_dict
    
    # Utility methods from FlowEulerSampler (need to be accessible)
    def _inference_model(self, model, x_t, t, cond=None, **kwargs):
        """Run model inference using the parent sampler's method.
        
        This ensures that CFG and other sampling features work correctly
        by delegating to the actual sampler's _inference_model implementation.
        """
        # Get the parent sampler from the guidance strategy
        if hasattr(self, '_parent_sampler') and self._parent_sampler is not None:
            # Use the parent sampler's _inference_model method to handle CFG correctly
            return self._parent_sampler._inference_model(model, x_t, t, cond, enable_grad=True, **kwargs)
        else:
            raise ValueError("Parent sampler not set in guidance strategy. Cannot perform inference.")
            # Simple fallback to basic implementation if no parent sampler
            t_tensor = torch.tensor([1000 * t] * x_t.shape[0], device=x_t.device, dtype=torch.float32)
            return model(x_t, t_tensor, cond, **kwargs)
    
    def _v_to_xstart_eps(self, x_t, t, v, sigma_min=1e-5):
        """Convert velocity to x_start and epsilon."""
        eps = (1 - t) * v + x_t
        x_0 = (1 - sigma_min) * x_t - (sigma_min + (1 - sigma_min) * t) * v
        return x_0, eps
    
    def _xstart_to_v(self, x_t, t, x_0, sigma_min=1e-5):
        """Convert x_start prediction to velocity."""
        return ((1 - sigma_min) * x_t - x_0) / (sigma_min + (1 - sigma_min) * t)

    def _xprev_to_v(self, x_t, t, x_prev, t_prev):
        """Convert x_prev prediction to velocity prediction for flow matching."""
        # x_prev + v * (t - t_prev) = x_t
        return (x_t - x_prev) / (t - t_prev)

def create_extended_guidance_strategy(strategy_name: str, guidance_mode: GuidanceMode = GuidanceMode.X0_BASED, **kwargs):
    """Factory function to create extended guidance strategies.
    
    This function creates a unified strategy that works with both x0-based (original) 
    and xt-based (new) guidance methods.
    """
    from .voxel_guidance import create_guidance_strategy as create_original_strategy
    from .drag_guidance import create_drag_guidance_strategy
    
    # Create the base strategy (same for both x0-based and xt-based)
    if strategy_name.startswith("drag"):
        base_strategy = create_drag_guidance_strategy(strategy_name, **kwargs)
        # For drag guidance, use the special wrapper with the pre-created strategy
        wrapper = ExtendedDragGuidance(base_strategy, guidance_mode, **kwargs)
        wrapper.set_guidance_params(**kwargs)
        return wrapper
    else:
        # For voxel guidance strategies, use the unified wrapper
        base_strategy = create_original_strategy(strategy_name, **kwargs)
        wrapper = ExtendedGuidanceWrapper(base_strategy, guidance_mode)
        wrapper.set_guidance_params(**kwargs)
        return wrapper


class ExtendedGuidanceWrapper(ExtendedGuidanceBase):
    """Unified wrapper that handles both x0-based and xt-based guidance methods."""
    
    def __init__(self, base_strategy: VoxelGuidanceBase, guidance_mode: GuidanceMode):
        super().__init__(base_strategy.name, guidance_mode)
        self.base_strategy = base_strategy
        # Copy attributes from base strategy
        for attr in ['w_pos', 'w_neg', 'num_rays', 'max_ray_length']:
            if hasattr(base_strategy, attr):
                setattr(self, attr, getattr(base_strategy, attr))
    
    def compute_guidance_voxels(self, ss, target_voxels, batch_idx=0, occupied_coords_list=None, target_direction=None):
        return self.base_strategy.compute_guidance_voxels(ss, target_voxels, batch_idx, occupied_coords_list, target_direction)
    
    def apply_guidance(self, pred_x_0, decoder, target_point, guidance_strength, target_direction=None, **kwargs):
        return self.base_strategy.apply_guidance(pred_x_0, decoder, target_point, guidance_strength, target_direction, **kwargs)
    
    # The xt-based methods are inherited from ExtendedGuidanceBase and will work automatically
    # because _compute_guidance_loss() calls apply_guidance() which delegates to base_strategy


class ExtendedDragGuidance(ExtendedGuidanceBase):
    """Extended drag guidance supporting xt-based methods."""
    
    def __init__(self, base_strategy: DragGuidance, guidance_mode: GuidanceMode = GuidanceMode.X0_BASED, **kwargs):
        super().__init__(base_strategy.name, guidance_mode)
        
        # Use the pre-created drag strategy instead of creating our own
        self._drag_strategy = base_strategy
        
        # Copy attributes from base strategy
        for attr in ['neighborhood_size', 'feature_weight', 'content_preservation_weight', 'use_feature_supervision']:
            if hasattr(base_strategy, attr):
                setattr(self, attr, getattr(base_strategy, attr))
        
        # Store fixed drag info from unguided denoising (will be set later)
        self.fixed_drag_info = None
    
    def set_fixed_source_points(self, final_unguided_x0, decoder, target_points, mode):
        """Set fixed source points from the final unguided x_0 prediction."""
        assert mode in ['feature', 'voxel'], "Mode for drag guidance must be 'feature' or 'voxel'"
        self._drag_strategy.set_fixed_source_points(final_unguided_x0, decoder, target_points, mode)
        self.fixed_drag_info = self._drag_strategy.fixed_drag_info
    
    def compute_guidance_voxels(self, ss, target_voxels, batch_idx=0, occupied_coords_list=None, target_direction=None):
        # Drag guidance doesn't use this interface - it has its own loss computation
        return {'guidance_voxels': [], 'opposite_guidance_voxels': []}

    def _compute_drag_loss(self, pred_x, ref_x, decoder=None, mode='feature', enable_grad=True, **kwargs):
        """Compute drag loss using internal DragGuidance strategy.

        Supports (optional) feature supervision using intermediate block features:
          - kwargs['use_block_features'] == True
          - self.use_feature_supervision == True
          - mode == 'feature'
        Requires model/cond/t_prev to be present in kwargs (passed from xt-based method).
        """
        pred_x_interm = None
        ref_x_interm = None

        # If using feature supervision, we can optionally supervise on model block features
        use_block_features = bool(kwargs.get('use_block_features', False))
        if mode == 'feature' and getattr(self, "use_feature_supervision", False) and use_block_features:
            model = kwargs.get("model", None)
            cond = kwargs.get("cond", None)
            t_prev = kwargs.get("t_prev", None)
            feature_layers = kwargs.get("feature_layers", [-1])
            feature_unpatchify = bool(kwargs.get("feature_unpatchify", False))

            assert model is not None, "use_block_features=True requires kwargs['model']"
            assert t_prev is not None, "use_block_features=True requires kwargs['t_prev']"

            # 1) pred features (need grad)
            # NOTE: flow_euler._inference_model calls model(x, t_tensor, cond, **kwargs)
            # so our model.forward must accept **kwargs and parse return_features/feature_layers/feature_unpatchify.
            pred_out = self._parent_sampler._inference_model(
                model, pred_x, float(t_prev), cond,
                enable_grad=True,
                return_features=True,
                feature_layers=feature_layers,
                feature_unpatchify=feature_unpatchify,
            )
            if isinstance(pred_out, (tuple, list)) and len(pred_out) == 2:
                _, pred_x_interm = pred_out
            else:
                raise RuntimeError("Model did not return (pred, features) when return_features=True")

            # 2) ref features (no grad)
            with torch.no_grad():
                ref_out = self._parent_sampler._inference_model(
                    model, ref_x, float(t_prev), cond,
                    enable_grad=False,
                    return_features=True,
                    feature_layers=feature_layers,
                    feature_unpatchify=feature_unpatchify,
                )
                if isinstance(ref_out, (tuple, list)) and len(ref_out) == 2:
                    _, ref_x_interm = ref_out
                else:
                    raise RuntimeError("Model did not return (pred, features) for ref when return_features=True")

            # pass into DragGuidance
            kwargs = dict(kwargs)
            kwargs["pred_x_interm"] = pred_x_interm
            kwargs["ref_x_interm"] = ref_x_interm

        # Now compute loss via DragGuidance
        if mode == 'feature':
            guided_x_prev, loss_dict, error_dict = self._drag_strategy.apply_guidance(
                pred_x, ref_x,
                guidance_strength=0,
                mode=mode,
                calc_grad=False,
                enable_grad=enable_grad,
                **kwargs
            )
        else:  # voxel mode
            guided_x_0, loss_dict, error_dict = self._drag_strategy.apply_guidance(
                pred_x, ref_x,
                guidance_strength=0,
                decoder=decoder,
                mode=mode,
                calc_grad=False,
                enable_grad=enable_grad,
                **kwargs
            )

        loss = loss_dict.get('loss_drag')
        loss_is_tensor = isinstance(loss, torch.Tensor)
        if enable_grad:
            assert loss_is_tensor and loss.requires_grad, "Drag loss should be a tensor requiring grad"
            loss = loss.clone()
        if loss_is_tensor:
            loss_dict['loss_drag'] = loss_dict['loss_drag'].item()

        voxels_dict = {}
        return loss, voxels_dict, loss_dict, error_dict
