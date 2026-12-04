"""
Interpolation-based guidance loss.

Connects target points to occupied voxels using various methods.
"""
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn.functional as F
import numpy as np

from .base import GuidanceLoss
from ..core.data_structures import LossComputation, GuidanceInputs, GuidanceContext


class InterpolationLoss(GuidanceLoss):
    """Base class for interpolation-based guidance.

    Finds paths from target points to occupied voxels and computes loss
    to encourage interpolation (e.g., filling voxels along the path).
    """

    def __init__(self, method: str = 'nearest_line'):
        """
        Args:
            method: 'nearest_line' or 'sampled_ray'
        """
        assert method in ['nearest_line', 'sampled_ray']
        self.method = method

    def compute_loss(
        self,
        x_0: torch.Tensor,
        voxel_grid: torch.Tensor,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        **model_kwargs
    ) -> LossComputation:
        """Compute interpolation loss.

        Args:
            x_0: Predicted denoised state [B, C, D, H, W]
            voxel_grid: Current voxel occupancy [B, 1, D, H, W]
            context: Runtime context (not used much for interpolation)
            inputs: Guidance inputs (target_points, target_directions)
            config: GuidanceConfig
            **model_kwargs: Additional parameters (not used for interpolation)

        Returns:
            LossComputation with loss and details (source_info contains numpy arrays for storage)
        """
        # Find guidance voxels based on method
        if self.method == 'nearest_line':
            guidance_voxels, opposite_voxels, source_info = self._compute_nearest_line_voxels(
                inputs.target_points, voxel_grid, config, inputs.target_directions
            )
        elif self.method == 'sampled_ray':
            guidance_voxels, opposite_voxels, source_info = self._compute_sampled_ray_voxels(
                inputs.target_points, voxel_grid, config, inputs.target_directions
            )
        else:
            raise ValueError(f"Unknown method: {self.method}")

        # Compute loss on guidance voxels (positive and negative)
        loss, loss_dict = self._compute_voxel_occupancy_loss(
            voxel_grid, guidance_voxels, opposite_voxels, config
        )

        # Create visualization dict for VoxelVisualizer
        visualization_dict = self._create_visualization_dict(
            voxel_grid, guidance_voxels, opposite_voxels, inputs.target_points, source_info, config
        )

        # Merge source_info with visualization_dict
        merged_info = {**source_info, **visualization_dict}

        return LossComputation(
            loss=loss,
            loss_dict=loss_dict,
            source_info=merged_info
        )

    def get_loss_space(self) -> str:
        return 'voxel'

    def _compute_nearest_line_voxels(
        self,
        target_points: torch.Tensor,
        voxel_grid: torch.Tensor,
        config: Any,
        target_directions: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Find voxels along line to nearest occupied voxel.

        For each target point:
        1. Find nearest occupied voxel
        2. Sample voxels along line from target to nearest occupied
        3. Return these voxels as guidance voxels

        Args:
            target_points: [N, 3] in world coordinates
            voxel_grid: [B, 1, D, H, W]
            config: GuidanceConfig
            target_directions: Optional [N, 3] direction vectors (ignored for nearest_line)

        Returns:
            guidance_voxels: [M, 3] voxel indices
            opposite_voxels: [P, 3] voxel indices (empty for nearest_line)
            source_info: Dict with 'nearest_occupied', 'lines', etc.
        """
        from ..utils.voxel_ops import (
            find_occupied_voxels,
            world_to_voxel,
            sample_line_voxels
        )

        # Find all occupied voxels
        occupied_voxels = find_occupied_voxels(voxel_grid)  # [K, 3]

        if len(occupied_voxels) == 0:
            # No occupied voxels - return empty
            empty_voxels = torch.zeros((0, 3), device=voxel_grid.device)
            return empty_voxels, empty_voxels, {}

        # Convert target points to voxel space
        target_voxels = world_to_voxel(
            target_points, config.voxel_resolution, config.voxel_bounds
        )  # [N, 3]

        # Find nearest occupied voxel for each target
        distances = torch.cdist(
            target_voxels.float(), occupied_voxels.float()
        )  # [N, K]
        nearest_indices = distances.argmin(dim=1)  # [N]
        nearest_occupied = occupied_voxels[nearest_indices]  # [N, 3]

        # Sample voxels along lines
        guidance_voxels_list = []
        for i in range(len(target_voxels)):
            line_voxels = sample_line_voxels(
                target_voxels[i], nearest_occupied[i]
            )
            guidance_voxels_list.append(line_voxels)

        guidance_voxels = torch.cat(guidance_voxels_list, dim=0)  # [M, 3]

        # Convert to numpy for storage (prevent VRAM leaks)
        source_info = {
            'method': 'nearest_line',
            'target_voxels': target_voxels.detach().cpu().numpy(),  # Convert to numpy
            'nearest_occupied': nearest_occupied.detach().cpu().numpy(),  # Convert to numpy
            'num_guidance_voxels': len(guidance_voxels),
            'num_opposite_voxels': 0
        }

        # Nearest line doesn't use opposite voxels
        opposite_voxels = torch.zeros((0, 3), device=voxel_grid.device)

        return guidance_voxels, opposite_voxels, source_info

    def _compute_sampled_ray_voxels(
        self,
        target_points: torch.Tensor,
        voxel_grid: torch.Tensor,
        config: Any,
        target_directions: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """Cast rays from target points to sampled occupied voxels.

        Pure PyTorch implementation for better performance.

        For each target point:
        1. Sample multiple occupied voxels (filtered by angle if target_directions provided)
        2. Cast rays to each sampled voxel
        3. Find voxels along each ray up to first occupied
        4. Optionally compute opposite rays (angles > negative_angle_threshold)

        Args:
            target_points: [N, 3] in world coordinates (torch.Tensor)
            voxel_grid: [B, 1, D, H, W] (torch.Tensor)
            config: GuidanceConfig
            target_directions: Optional [N, 3] direction vectors in world coordinates (torch.Tensor)

        Returns:
            guidance_voxels: [M, 3] voxel indices (positive rays)
            opposite_voxels: [P, 3] voxel indices (negative rays)
            source_info: Dict with ray information
        """
        from ..utils.voxel_ops import (
            find_occupied_voxels,
            world_to_voxel,
            ray_cast_to_first_occupied
        )

        device = voxel_grid.device

        # Find all occupied voxels
        occupied_voxels = find_occupied_voxels(voxel_grid)  # [K, 3]

        if len(occupied_voxels) == 0:
            empty_voxels = torch.zeros((0, 3), device=device, dtype=torch.long)
            return empty_voxels, empty_voxels, {}

        # Convert target points to voxel space
        target_voxels = world_to_voxel(
            target_points, config.voxel_resolution, config.voxel_bounds
        )  # [N, 3]

        # Get parameters from config
        num_rays = config.num_rays
        w_positive = config.w_positive
        w_negative = config.w_negative
        positive_angle_threshold = config.positive_angle_threshold * (torch.pi / 180.0)  # Convert to radians
        negative_angle_threshold = config.negative_angle_threshold * (torch.pi / 180.0)  # Convert to radians

        # Normalize target_directions if provided
        target_directions_normalized = None
        if target_directions is not None:
            if not isinstance(target_directions, torch.Tensor):
                target_directions = torch.tensor(target_directions, device=device, dtype=torch.float32)
            else:
                target_directions = target_directions.to(device=device, dtype=torch.float32)

            # Ensure shape [N, 3]
            if target_directions.ndim == 1:
                target_directions = target_directions.unsqueeze(0)

            # Normalize each direction vector
            norms = torch.norm(target_directions, dim=1, keepdim=True)
            target_directions_normalized = target_directions / (norms + 1e-8)

        guidance_voxels_list = []
        opposite_voxels_list = []

        for i in range(len(target_voxels)):
            target_voxel = target_voxels[i]  # [3]

            if target_directions_normalized is not None and (w_positive > 0 or w_negative > 0):
                # Filter occupied voxels by angle
                target_dir = target_directions_normalized[i] if target_directions_normalized.shape[0] > 1 else target_directions_normalized[0]

                # Compute ray directions from target to all occupied voxels
                ray_directions = occupied_voxels.float() - target_voxel.float()  # [K, 3]
                ray_norms = torch.norm(ray_directions, dim=1, keepdim=True)  # [K, 1]
                valid_mask = (ray_norms[:, 0] > 1e-8)

                if not valid_mask.any():
                    continue

                # Normalize ray directions
                ray_directions_normalized = ray_directions[valid_mask] / ray_norms[valid_mask]
                valid_occupied = occupied_voxels[valid_mask]

                # Compute angles using dot product
                dot_products = torch.matmul(ray_directions_normalized, target_dir)  # [K_valid]
                angles = torch.acos(torch.clamp(dot_products, -1.0, 1.0))  # [K_valid] in radians

                # Filter for positive rays (within positive_angle_threshold)
                if w_positive > 0:
                    positive_mask = angles <= positive_angle_threshold
                    positive_occupied = valid_occupied[positive_mask]

                    # Sample from positive voxels
                    if len(positive_occupied) > 0:
                        num_samples = min(num_rays, len(positive_occupied))
                        if num_samples == len(positive_occupied):
                            sampled_positive = positive_occupied
                        else:
                            # Random sampling
                            perm = torch.randperm(len(positive_occupied), device=device)
                            sampled_positive = positive_occupied[perm[:num_samples]]

                        # Cast rays to each sampled positive voxel
                        for sampled_voxel in sampled_positive:
                            ray_voxels = ray_cast_to_first_occupied(
                                target_voxel,
                                sampled_voxel,
                                voxel_grid,
                                all_voxels=False  # Stop at first occupied
                            )
                            guidance_voxels_list.append(ray_voxels)

                # Filter for opposite rays (beyond negative_angle_threshold)
                if w_negative > 0:
                    opposite_mask = angles > negative_angle_threshold
                    opposite_occupied = valid_occupied[opposite_mask]

                    # Sample from opposite voxels
                    if len(opposite_occupied) > 0:
                        num_samples = min(num_rays, len(opposite_occupied))
                        if num_samples == len(opposite_occupied):
                            sampled_opposite = opposite_occupied
                        else:
                            # Random sampling
                            perm = torch.randperm(len(opposite_occupied), device=device)
                            sampled_opposite = opposite_occupied[perm[:num_samples]]

                        # Cast rays to each sampled opposite voxel
                        for sampled_voxel in sampled_opposite:
                            ray_voxels = ray_cast_to_first_occupied(
                                target_voxel,
                                sampled_voxel,
                                voxel_grid,
                                all_voxels=True  # Include all voxels along ray
                            )
                            opposite_voxels_list.append(ray_voxels)
            else:
                # No target direction - sample randomly from all occupied voxels
                num_samples = min(num_rays, len(occupied_voxels))
                if num_samples == len(occupied_voxels):
                    sampled_occupied = occupied_voxels
                else:
                    # Random sampling
                    perm = torch.randperm(len(occupied_voxels), device=device)
                    sampled_occupied = occupied_voxels[perm[:num_samples]]

                # Cast rays to each sampled voxel
                for sampled_voxel in sampled_occupied:
                    ray_voxels = ray_cast_to_first_occupied(
                        target_voxel,
                        sampled_voxel,
                        voxel_grid,
                        all_voxels=False
                    )
                    guidance_voxels_list.append(ray_voxels)

        # Concatenate and deduplicate guidance voxels
        if guidance_voxels_list:
            guidance_voxels = torch.cat(guidance_voxels_list, dim=0)
            # Remove duplicates
            guidance_voxels = torch.unique(guidance_voxels, dim=0)
        else:
            guidance_voxels = torch.zeros((0, 3), device=device, dtype=torch.long)

        # Concatenate and deduplicate opposite voxels
        if opposite_voxels_list:
            opposite_voxels = torch.cat(opposite_voxels_list, dim=0)
            # Remove duplicates
            opposite_voxels = torch.unique(opposite_voxels, dim=0)
        else:
            opposite_voxels = torch.zeros((0, 3), device=device, dtype=torch.long)

        # Convert to numpy for storage (prevent VRAM leaks)
        source_info = {
            'method': 'sampled_ray',
            'target_voxels': target_voxels.detach().cpu().numpy(),  # Convert to numpy
            'num_rays': num_rays,
            'num_guidance_voxels': len(guidance_voxels),
            'num_opposite_voxels': len(opposite_voxels),
            'has_target_direction': target_directions is not None,
            'w_positive': w_positive,
            'w_negative': w_negative
        }

        return guidance_voxels, opposite_voxels, source_info

    def _compute_voxel_occupancy_loss(
        self,
        voxel_grid: torch.Tensor,
        guidance_voxels: torch.Tensor,
        opposite_voxels: torch.Tensor,
        config: Any
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute loss to encourage occupancy at guidance voxels and penalize opposite voxels.

        Args:
            voxel_grid: [B, 1, D, H, W]
            guidance_voxels: [M, 3] positive voxel indices (encourage occupancy)
            opposite_voxels: [P, 3] opposite voxel indices (penalize occupancy)
            config: GuidanceConfig

        Returns:
            loss: Scalar loss (weighted sum of positive and negative losses)
            loss_dict: Dict with loss components
        """
        device = voxel_grid.device
        D, H, W = voxel_grid.shape[2:]

        # Initialize losses
        positive_loss = torch.tensor(0.0, device=device)
        negative_loss = torch.tensor(0.0, device=device)
        mean_positive_occ = torch.tensor(0.0, device=device)
        mean_negative_occ = torch.tensor(0.0, device=device)

        # Positive loss: encourage occupancy at guidance voxels
        if len(guidance_voxels) > 0 and config.w_positive > 0:
            # Clamp indices to valid range
            guidance_voxels = guidance_voxels.long()
            guidance_voxels[:, 0] = guidance_voxels[:, 0].clamp(0, D - 1)
            guidance_voxels[:, 1] = guidance_voxels[:, 1].clamp(0, H - 1)
            guidance_voxels[:, 2] = guidance_voxels[:, 2].clamp(0, W - 1)

            # Sample occupancy at guidance voxels
            occupancy_values = voxel_grid[
                0, 0,
                guidance_voxels[:, 0],
                guidance_voxels[:, 1],
                guidance_voxels[:, 2]
            ]  # [M]

            # Loss: minimize distance from occupied (1.0)
            # Using L2 loss: (occupancy - 1.0)^2
            occupancy_values_clamped = torch.clamp(occupancy_values, max=1.0)
            # positive_loss = F.mse_loss(occupancy_values_clamped, torch.ones_like(occupancy_values_clamped)) * 0.0001 * len(guidance_voxels)
            positive_loss = torch.mean((occupancy_values_clamped-1)**2) * 0.0001 * len(guidance_voxels)
            mean_positive_occ = occupancy_values.mean()

        # Negative loss: penalize occupancy at opposite voxels
        if len(opposite_voxels) > 0 and config.w_negative > 0:
            # Clamp indices to valid range
            opposite_voxels = opposite_voxels.long()
            opposite_voxels[:, 0] = opposite_voxels[:, 0].clamp(0, D - 1)
            opposite_voxels[:, 1] = opposite_voxels[:, 1].clamp(0, H - 1)
            opposite_voxels[:, 2] = opposite_voxels[:, 2].clamp(0, W - 1)

            # Sample occupancy at opposite voxels
            opposite_occupancy = voxel_grid[
                0, 0,
                opposite_voxels[:, 0],
                opposite_voxels[:, 1],
                opposite_voxels[:, 2]
            ]  # [P]

            # Loss: minimize occupancy (target = -1.0, assuming occupancy in [-1, 1])
            # Clamp to avoid extreme values
            opposite_occupancy_clamped = torch.clamp(opposite_occupancy, min=-1.0)
            # negative_loss = F.mse_loss(opposite_occupancy_clamped, -torch.ones_like(opposite_occupancy_clamped)) * 0.0001 * len(opposite_voxels)
            negative_loss = torch.mean((opposite_occupancy_clamped+1)**2) * 0.0001 * len(opposite_voxels)
            mean_negative_occ = opposite_occupancy.mean()

        # Weighted total loss
        total_loss = config.w_positive * positive_loss + config.w_negative * negative_loss

        loss_dict = {
            'loss_voxel': total_loss.item(),
            'loss_positive': positive_loss.item(),
            'loss_negative': negative_loss.item(),
            # 'main_loss_name': 'loss_voxel',
            'mean_positive_occupancy': mean_positive_occ.item(),
            'mean_negative_occupancy': mean_negative_occ.item(),
            'num_guidance_voxels': len(guidance_voxels),
            'num_opposite_voxels': len(opposite_voxels),
        }

        return total_loss, loss_dict

    def _create_visualization_dict(
        self,
        voxel_grid: torch.Tensor,
        guidance_voxels: torch.Tensor,
        opposite_voxels: torch.Tensor,
        target_points: torch.Tensor,
        source_info: Dict[str, Any],
        config: Any
    ) -> Dict[str, Any]:
        """Create visualization dictionary for VoxelVisualizer.

        This matches the format expected by VoxelVisualizer (see voxel_guidance.py).

        Args:
            voxel_grid: [B, 1, D, H, W] occupancy grid
            guidance_voxels: [M, 3] guidance voxel indices
            opposite_voxels: [P, 3] opposite voxel indices
            target_points: [N, 3] target points in world coordinates
            source_info: Dict with method-specific source information
            config: GuidanceConfig

        Returns:
            Dict with visualization data:
                - target_point: [N, 3] target points in world coords
                - guidance_voxels_world: List[np.ndarray] per batch
                - guidance_voxels_occ: List[np.ndarray] per batch
                - opposite_guidance_voxels_world: List[np.ndarray] per batch
                - opposite_guidance_voxels_occ: List[np.ndarray] per batch
                - occupied_pred_voxels_world: List[np.ndarray] per batch
                - occupied_pred_voxels_occ: List[np.ndarray] per batch
        """
        from ..utils.voxel_ops import voxel_to_world, find_occupied_voxels

        B = voxel_grid.shape[0]
        resolution = voxel_grid.shape[-1]
        bounds = config.voxel_bounds

        # Convert target points to numpy
        if isinstance(target_points, torch.Tensor):
            target_points_np = target_points.detach().cpu().numpy()
        else:
            target_points_np = target_points

        viz_dict = {
            'target_point': target_points_np,
            'guidance_voxels_world': [],
            'guidance_voxels_occ': [],
            'opposite_guidance_voxels_world': [],
            'opposite_guidance_voxels_occ': [],
            'occupied_pred_voxels_world': [],
            'occupied_pred_voxels_occ': [],
            'slice_pred_voxels_z0': [],
        }

        # Convert guidance voxels to world coordinates once (shared across batches)
        if len(guidance_voxels) > 0:
            guidance_voxels_np = guidance_voxels.detach().cpu().numpy()
            guidance_world = voxel_to_world(
                guidance_voxels_np, resolution, bounds
            )
        else:
            guidance_world = None

        # Convert opposite voxels to world coordinates once (shared across batches)
        if len(opposite_voxels) > 0:
            opposite_voxels_np = opposite_voxels.detach().cpu().numpy()
            opposite_world = voxel_to_world(
                opposite_voxels_np, resolution, bounds
            )
        else:
            opposite_world = None

        # Process each batch
        for b in range(B):
            # Guidance voxels
            if len(guidance_voxels) > 0:
                # Get occupancy values at guidance voxels
                guidance_occ = voxel_grid[
                    b, 0,
                    guidance_voxels[:, 0],
                    guidance_voxels[:, 1],
                    guidance_voxels[:, 2]
                ].detach().cpu().numpy()

                viz_dict['guidance_voxels_world'].append(guidance_world)
                viz_dict['guidance_voxels_occ'].append(guidance_occ)
            else:
                viz_dict['guidance_voxels_world'].append(np.array([]).reshape(0, 3))
                viz_dict['guidance_voxels_occ'].append(np.array([]))

            # Opposite guidance voxels
            if len(opposite_voxels) > 0:
                # Get occupancy values at opposite voxels
                opposite_occ = voxel_grid[
                    b, 0,
                    opposite_voxels[:, 0],
                    opposite_voxels[:, 1],
                    opposite_voxels[:, 2]
                ].detach().cpu().numpy()

                viz_dict['opposite_guidance_voxels_world'].append(opposite_world)
                viz_dict['opposite_guidance_voxels_occ'].append(opposite_occ)
            else:
                viz_dict['opposite_guidance_voxels_world'].append(np.array([]).reshape(0, 3))
                viz_dict['opposite_guidance_voxels_occ'].append(np.array([]))

            # Occupied voxels (all voxels with occupancy > 0)
            occupied_voxels = find_occupied_voxels(voxel_grid[b:b+1], threshold=0.0)

            if len(occupied_voxels) > 0:
                occupied_world = voxel_to_world(
                    occupied_voxels.cpu().numpy(), resolution, bounds
                )
                occupied_occ = voxel_grid[
                    b, 0,
                    occupied_voxels[:, 0],
                    occupied_voxels[:, 1],
                    occupied_voxels[:, 2]
                ].detach().cpu().numpy()

                viz_dict['occupied_pred_voxels_world'].append(occupied_world)
                viz_dict['occupied_pred_voxels_occ'].append(occupied_occ)
            else:
                viz_dict['occupied_pred_voxels_world'].append(np.array([]).reshape(0, 3))
                viz_dict['occupied_pred_voxels_occ'].append(np.array([]))

            
            viz_dict['slice_pred_voxels_z0'].append(
                voxel_grid[b, 0, :, :, resolution // 2].detach().cpu().numpy()
            )

        return viz_dict
