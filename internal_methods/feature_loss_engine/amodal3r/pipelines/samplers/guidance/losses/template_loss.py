"""
Template matching guidance loss.

Matches patterns from a reference (unguided) template to the guided output.
"""
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn.functional as F

from .base import GuidanceLoss
from ..core.data_structures import LossComputation


class TemplateLoss(GuidanceLoss):
    """Base class for template matching guidance.

    Compares guided output against a fixed template pattern.
    The template is built from an unguided reference run.
    """

    def __init__(self, loss_space: str = 'voxel', neighborhood_size: int = 3,
                 use_distance_weighting: bool = False,
                 distance_mode: str = 'per_pair',
                 encoder: Optional[torch.nn.Module] = None,
                 feature_loss_type: str = 'l2',
                 feature_ref_source: str = 'encoder',
                 feature_use_translation: bool = True):
        """
        Args:
            loss_space: 'voxel' or 'feature'
            neighborhood_size: Size of neighborhood for matching (e.g., 3 for 3x3x3)
            use_distance_weighting: If True, apply distance-based weighting to loss
            distance_mode: 'per_pair' (distance to corresponding source/target) or
                          'global_min' (min distance to any source/target, for backward compatibility)
            encoder: Optional external encoder for feature/latent extraction
            feature_loss_type: 'l2' or 'cosine' - loss type for feature space matching
            feature_ref_source: 'encoder' or 'latent' for feature template reference
            feature_use_translation: Whether to apply %4 translation before building feature reference
        """
        assert loss_space in ['voxel', 'feature']
        assert distance_mode in ['per_pair', 'global_min']
        assert feature_loss_type in ['l2', 'cosine']
        assert feature_ref_source in ['encoder', 'latent']
        self.loss_space = loss_space
        self.neighborhood_size = neighborhood_size
        self.use_distance_weighting = use_distance_weighting
        self.distance_mode = distance_mode
        self.feature_loss_type = feature_loss_type
        self.feature_ref_source = feature_ref_source
        self.feature_use_translation = feature_use_translation
        self._feature_debug_header_printed = False
        # Optional external encoder for feature/latent extraction if needed by strategies
        self.encoder = encoder
        print(f"TemplateLoss: loss_space={loss_space}, neighborhood_size={neighborhood_size}, "
              f"use_distance_weighting={use_distance_weighting}, distance_mode={distance_mode}, "
              f"feature_loss_type={feature_loss_type}, feature_ref_source={feature_ref_source}, "
              f"feature_use_translation={feature_use_translation}")
        print(f"Using external encoder: {encoder is not None}")

        # Template data (set via set_template)
        self.template_source_points: Optional[torch.Tensor] = None  # [N, 3] in world coords
        self.template_source_neighborhoods: Optional[torch.Tensor] = None  # [N, ...] pre-extracted neighborhoods
        self.template_data: Optional[torch.Tensor] = None  # Full template grid (for reference)
        self.source_voxels_coords: Optional[torch.Tensor] = None  # [N, 3] in voxel coords
        self.target_voxels_coords: Optional[torch.Tensor] = None  # [N, 3] in voxel coords
        self.ref_ss: Optional[torch.Tensor] = None  # [B, 1, D, H, W]

        # Distance weights for distance-based weighting
        # Each element is a tensor [M] of distance weights for that pair's neighborhood
        # Both modes (per_pair and global_min) output the same structure
        self.template_target_distance_weights: Optional[list] = None  # List of [M] per pair
        self.template_source_distance_weights: Optional[list] = None  # List of [M] per pair

        # ---------------- Phase1: dynamic anchors state (new guidance) ----------------
        self._dyn_source_voxels: Optional[torch.Tensor] = None   # [B, N, 3] (voxel coords)
        self._dyn_source_dists: Optional[torch.Tensor] = None    # [B, N] (L2 voxel dist)

    def _maybe_update_dynamic_anchors_voxel(
        self,
        context: 'GuidanceContext',
        inputs: 'GuidanceInputs',
        voxel_grid: torch.Tensor,
        config: Any,
        **model_kwargs
    ) -> None:
        """Phase1 DynamicAnchor for new guidance framework (voxel template loss only).

        Uses CURRENT step's voxel_grid (decoded from x0hat) to find nearest occupied voxel as source anchor.
        Then recomputes pairwise common neighborhoods so target/source coord counts match exactly.

        Controls are passed via model_kwargs (from guidance_kwargs):
          - dynamic_anchors: bool
          - anchor_warmup_steps: int
          - anchor_update_every_k: int
          - anchor_min_improve: float
          - anchor_verbose: bool
        """
        if not bool(model_kwargs.get('dynamic_anchors', False)):
            return
        if self.loss_space != 'voxel':
            return  # Phase1 only for voxel mode

        step_idx = int(getattr(context, "step_idx", 0))
        warmup_steps = int(model_kwargs.get('anchor_warmup_steps', 0))
        update_every_k = int(model_kwargs.get('anchor_update_every_k', 1))
        min_improve = float(model_kwargs.get('anchor_min_improve', 0.0))
        verbose = bool(model_kwargs.get('anchor_verbose', True))

        if step_idx < warmup_steps:
            return
        if update_every_k <= 0:
            return
        if (step_idx % update_every_k) != 0:
            return

        device = voxel_grid.device
        B = voxel_grid.shape[0]
        resolution = voxel_grid.shape[-1]

        # ---- targets: support (N,3) or (B,N,3) ----
        tp = inputs.target_points
        if isinstance(tp, torch.Tensor):
            tpw = tp.detach()
        else:
            tpw = torch.tensor(tp, device=device, dtype=torch.float32)

        if tpw.ndim == 2:
            # (N,3) -> broadcast
            tpw = tpw.unsqueeze(0).expand(B, -1, -1)  # (B,N,3)
        elif tpw.ndim == 3:
            if tpw.shape[0] != B:
                raise ValueError(f"DynamicAnchor: target_points batch {tpw.shape[0]} != voxel_grid batch {B}")
        else:
            raise ValueError(f"DynamicAnchor: target_points must be (N,3) or (B,N,3), got {tpw.shape}")

        # Convert world->voxel in [0, resolution-1] (same mapping as voxel_ops.world_to_voxel)
        # world coords assumed in [-0.5, 0.5]
        target_voxels = ((tpw + 0.5) * resolution).clamp(0, resolution - 1).to(torch.int64)  # (B,N,3)

        # Find occupied voxels in current voxel_grid per batch
        # occupancy threshold consistent with other code paths
        occ_mask = voxel_grid[:, 0] > 0.0  # (B,D,H,W)
        occupied_list = [torch.nonzero(occ_mask[b], as_tuple=False) for b in range(B)]  # list of (K,3)

        new_source_voxels = []
        new_source_dists = []
        for b in range(B):
            occ = occupied_list[b]
            if occ.numel() == 0:
                # fallback: keep old if exists else use target itself
                if self._dyn_source_voxels is not None and self._dyn_source_dists is not None:
                    new_source_voxels.append(self._dyn_source_voxels[b])
                    new_source_dists.append(self._dyn_source_dists[b])
                else:
                    tv = target_voxels[b]
                    new_source_voxels.append(tv)
                    new_source_dists.append(torch.zeros(tv.shape[0], device=device, dtype=torch.float32))
                continue

            tv = target_voxels[b].to(torch.float32)     # (N,3)
            ov = occ.to(torch.float32)                  # (K,3)
            dist = torch.cdist(tv, ov, p=2)             # (N,K)
            nn_idx = dist.argmin(dim=1)                 # (N,)
            nn_dist = dist.gather(1, nn_idx[:, None]).squeeze(1)  # (N,)
            nn_vox = occ[nn_idx]                        # (N,3) int

            new_source_voxels.append(nn_vox)
            new_source_dists.append(nn_dist)

        new_source_voxels = torch.stack(new_source_voxels, dim=0)  # (B,N,3)
        new_source_dists = torch.stack(new_source_dists, dim=0)    # (B,N)

        # Hysteresis: update only if improved enough, per target
        if self._dyn_source_voxels is None or self._dyn_source_dists is None:
            updated_mask = torch.ones_like(new_source_dists, dtype=torch.bool)
            self._dyn_source_voxels = new_source_voxels
            self._dyn_source_dists = new_source_dists
        else:
            improve = self._dyn_source_dists - new_source_dists  # positive => better
            updated_mask = improve >= min_improve                # (B,N)
            if updated_mask.any():
                self._dyn_source_voxels = torch.where(
                    updated_mask[..., None], new_source_voxels, self._dyn_source_voxels
                )
                self._dyn_source_dists = torch.where(
                    updated_mask, new_source_dists, self._dyn_source_dists
                )

        # Recompute common neighborhoods (pairwise) using current anchors
        # We store coords as numpy arrays like setup_from_reference() does
        # For template matching, we still sample source neighborhood values from reference grid (self.template_data == ss_final)
        # but at updated source coords.
        target_coords_all = []
        source_coords_all = []
        for b in range(B):
            tgt_list, src_list = self._find_common_neighborhoods(
                target_voxels[b], self._dyn_source_voxels[b], resolution, neighborhood_size=self.neighborhood_size
            )
            target_coords_all.append(tgt_list)
            source_coords_all.append(src_list)

        # For now, keep per-template coords as batch-0 for visualization; loss uses batch-0 coords lists anyway.
        # (TemplateLoss neighborhoods extraction currently assumes grid[0,...] in _extract_neighborhood_values)
        # So require B==1 for correctness unless you extend _extract_neighborhood_values to be batch-aware.
        if B != 1:
            raise AssertionError(
                "DynamicAnchor(new-guidance) currently requires B==1 because TemplateLoss neighborhood extraction "
                "uses batch index 0. Extend _extract_neighborhood_values to be batch-aware to support B>1."
            )

        # Update coords and source neighborhoods for loss
        self.template_target_coords = target_coords_all[0]
        self.template_source_coords = source_coords_all[0]
        self.template_source_neighborhoods = self._extract_neighborhood_values(self.template_data, self.template_source_coords)

        # Logging
        if verbose and updated_mask.any():
            # report only updated entries
            if self._dyn_source_dists is not None:
                num_updated = int(updated_mask.sum().item())
                # for stats use improve computed above if available
                if 'improve' in locals():
                    imp_vals = improve[updated_mask].detach().cpu()
                    imp_mean = float(imp_vals.mean().item()) if imp_vals.numel() else 0.0
                    imp_max = float(imp_vals.max().item()) if imp_vals.numel() else 0.0
                else:
                    imp_mean, imp_max = 0.0, 0.0
                print(
                    f"[DynamicAnchors/new] step={step_idx} updated={num_updated} "
                    f"improve_mean={imp_mean:.3f} improve_max={imp_max:.3f} "
                    f"(warmup={warmup_steps}, every_k={update_every_k}, min_improve={min_improve})"
                )

    def compute_loss(
        self,
        x_0: torch.Tensor,
        voxel_grid: torch.Tensor,
        context: 'GuidanceContext',
        inputs: 'GuidanceInputs',
        config: Any,
        **model_kwargs
    ) -> LossComputation:
        """Compute template matching loss."""
        if self.template_source_points is None or self.template_data is None:
            raise RuntimeError("Template not set. Call set_template() first.")

        # -------- Phase1 hook: dynamic anchors for voxel template loss --------
        if self.loss_space == 'voxel':
            self._maybe_update_dynamic_anchors_voxel(
                context=context,
                inputs=inputs,
                voxel_grid=voxel_grid,
                config=config,
                **model_kwargs
            )
        # -------------------------------------------------------------------

        if self.loss_space == 'voxel':
            loss_computation = self._compute_voxel_template_loss(
                inputs.target_points, voxel_grid, config
            )
        elif self.loss_space == 'feature':
            loss_computation = self._compute_feature_template_loss(
                inputs.target_points, x_0, voxel_grid, config, context.model,
                context.decoder, context.cond, context.x_t, context.feature_extractor,
                **model_kwargs
            )
        else:
            raise ValueError(f"Unknown loss_space: {self.loss_space}")

        # ... existing visualization merge logic ...
        viz_dict = self._create_visualization_dict(
            voxel_grid, inputs.target_points, config, context.decoder, x_0,
            loss_source_info=loss_computation.source_info,
            reference_x_0_current=context.reference_x_0
        )
        if loss_computation.source_info is None:
            loss_computation.source_info = viz_dict
        else:
            loss_computation.source_info.update(viz_dict)

        return loss_computation

    def setup_from_reference(
        self,
        final_unguided_x0: torch.Tensor,
        decoder: Any,
        target_points: torch.Tensor,
    ):
        """Setup template from unguided reference trajectory.

        This implements the drag guidance pattern:
        1. Decode reference x0 to get voxel occupancy
        2. For each target point, find nearest occupied voxel (source point)
        3. Extract common neighborhoods around target and source
        4. Store source neighborhoods and coordinates for matching

        Note: Reference x0 list for visualization is passed through guidance_extras
        at runtime, not stored here.

        Args:
            final_unguided_x0: Final x_0 from unguided denoising [B, C, D_lat, H_lat, W_lat]
            decoder: Decoder function to convert latent to voxel occupancy
            target_points: Target points [N, 3] in world coords
        """
        from ..utils.voxel_ops import world_to_voxel, find_occupied_voxels, voxel_to_world

        device = final_unguided_x0.device

        # Decode reference to get voxels
        ss_final = decoder(final_unguided_x0)  # [B, 1, D_vox, H_vox, W_vox]
        voxel_resolution = ss_final.shape[-1]  # e.g., 64
        feature_resolution = final_unguided_x0.shape[-1]  # e.g., 16

        # Use voxel resolution for finding source points (higher precision)
        target_voxels = world_to_voxel(
            target_points, resolution=voxel_resolution, bounds=(-0.5, 0.5)
        )  # [N, 3]

        # Find occupied voxels in reference
        occupied_voxels = find_occupied_voxels(ss_final, threshold=0.0)  # [K, 3]

        if len(occupied_voxels) == 0:
            print("Warning: No occupied voxels in reference template")
            # Fallback: use target points as source points
            source_voxels = target_voxels
        else:
            # Find nearest occupied voxel for each target
            distances = torch.cdist(target_voxels.float(), occupied_voxels.float())  # [N, K]
            nearest_indices = distances.argmin(dim=1)  # [N]
            source_voxels = occupied_voxels[nearest_indices]  # [N, 3] in voxel space

        # Convert source voxels to world coords
        source_points = voxel_to_world(
            source_voxels.cpu().numpy(), resolution=voxel_resolution, bounds=(-0.5, 0.5)
        )
        source_points = torch.tensor(source_points, device=device, dtype=torch.float32)

        # Extract common neighborhoods at appropriate resolution
        if self.loss_space == 'voxel':
            # Work in voxel space (64³)
            target_coords_list, source_coords_list = self._find_common_neighborhoods(
                target_voxels, source_voxels, voxel_resolution, neighborhood_size=self.neighborhood_size
            )
            reference_grid = ss_final  # [B, 1, D, H, W]
        else:  # feature
            # Convert to feature space (16³)
            scale_factor = feature_resolution / voxel_resolution
            target_voxels_feat = (target_voxels.float() * scale_factor).long().clamp(0, feature_resolution - 1)
            source_voxels_feat = (source_voxels.float() * scale_factor).long().clamp(0, feature_resolution - 1)
            # Scale neighborhood size from voxel space to feature space (e.g., 64->16 uses scale_factor=0.25)
            neighborhood_size = max(1, int(round(self.neighborhood_size * scale_factor)))
            # Ensure odd size to keep a well-defined center
            if neighborhood_size % 2 == 0:
                neighborhood_size = max(1, neighborhood_size - 1)
            target_coords_list, source_coords_list = self._find_common_neighborhoods(
                target_voxels_feat, source_voxels_feat, feature_resolution, neighborhood_size=neighborhood_size
            )
            print(f"neighborhood_size: {pow(len(target_coords_list[0]), 1/3)}")
            reference_grid = final_unguided_x0  # [B, C, D, H, W]
            self.ref_ss = ss_final  # [B, 1, D, H, W]
            self.target_voxels_coords_feat = target_voxels_feat
            self.source_voxels_coords_feat = source_voxels_feat

        # Extract source neighborhood values from reference
        source_neighborhoods = self._extract_neighborhood_values(
            reference_grid, source_coords_list
        )

        # Compute distance weights if needed
        if self.use_distance_weighting:
            # Determine which resolution to use
            resolution_for_dist = voxel_resolution if self.loss_space == 'voxel' else feature_resolution
            target_voxels_for_dist = target_voxels if self.loss_space == 'voxel' else target_voxels_feat
            source_voxels_for_dist = source_voxels if self.loss_space == 'voxel' else source_voxels_feat

            target_distance_weights, source_distance_weights = self._compute_distance_weights(
                target_voxels_for_dist,
                source_voxels_for_dist,
                target_coords_list,
                source_coords_list,
                resolution_for_dist,
                device=device
            )
            self.template_target_distance_weights = target_distance_weights
            self.template_source_distance_weights = source_distance_weights
        else:
            self.template_target_distance_weights = None
            self.template_source_distance_weights = None

        # Store template info
        self.template_source_points = source_points
        self.template_data = reference_grid
        self.template_source_neighborhoods = source_neighborhoods  # List of tensors per pair
        self.template_target_coords = target_coords_list  # List of coord arrays per pair
        self.template_source_coords = source_coords_list  # List of coord arrays per pair
        self.source_voxels_coords = source_voxels # [N, 3] in voxel coords
        self.target_voxels_coords = target_voxels # [N, 3] in voxel coords

        print(f"Template setup: {len(source_points)} source points, {len(source_neighborhoods)} neighborhoods")

    def _compute_distance_weights(
        self,
        target_voxels: torch.Tensor,
        source_voxels: torch.Tensor,
        target_coords_list: list,
        source_coords_list: list,
        resolution: int,
        device: str = 'cpu'
    ) -> Tuple[list, list]:
        """Compute distance-based weights for loss computation.

        Two modes:
        - per_pair: Distance from each neighborhood voxel to its corresponding target/source point
        - global_min: Min distance from each voxel to any target/source point

        Both modes output the same shape: lists of [M] tensors per pair.

        Args:
            target_voxels: [N, 3] target voxel coordinates
            source_voxels: [N, 3] source voxel coordinates
            target_coords_list: List of [M, 3] coordinate arrays per target neighborhood
            source_coords_list: List of [M, 3] coordinate arrays per source neighborhood
            resolution: Grid resolution
            device: Device to compute on

        Returns:
            Tuple of (target_distance_weights_list, source_distance_weights_list)
            Each is a list of [M] tensors, one per pair
        """
        if self.distance_mode == 'per_pair':
            # In per_pair mode, distance is always from neighborhood voxel to its center (target/source point)
            # Since neighborhoods are centered around points, we can create a local distance template
            # and crop it according to _find_common_neighborhoods logic
            target_distance_weights = []
            source_distance_weights = []

            for i, (target_coords, source_coords) in enumerate(zip(target_coords_list, source_coords_list)):
                if len(target_coords) == 0:
                    target_distance_weights.append(torch.tensor([], device=device))
                    source_distance_weights.append(torch.tensor([], device=device))
                    continue

                # Target/source points for this pair
                target_point = target_voxels[i].float().to(device)  # [3]
                source_point = source_voxels[i].float().to(device)  # [3]

                # Convert coords to tensors
                target_coords_tensor = torch.tensor(target_coords, device=device, dtype=torch.float32)  # [M, 3]
                source_coords_tensor = torch.tensor(source_coords, device=device, dtype=torch.float32)  # [M, 3]

                # Distance from each target neighborhood voxel to target point (center)
                d_to_target = torch.norm(target_coords_tensor - target_point.unsqueeze(0), dim=1)  # [M]
                # Distance from each source neighborhood voxel to source point (center)
                d_to_source = torch.norm(source_coords_tensor - source_point.unsqueeze(0), dim=1)  # [M]

                # Normalize: divide by resolution, scale by 1/0.6, clamp to [0, 1]
                d_to_target = (d_to_target / resolution / 0.6).clamp_max(1.0)
                d_to_source = (d_to_source / resolution / 0.6).clamp_max(1.0)

                target_distance_weights.append(d_to_target)
                source_distance_weights.append(d_to_source)

            return target_distance_weights, source_distance_weights

        elif self.distance_mode == 'global_min':
            # Compute global distance maps over full grid, then extract crops for each pair
            # Create coordinate grids
            coords = torch.meshgrid(
                torch.arange(resolution, dtype=torch.float32, device=device),
                torch.arange(resolution, dtype=torch.float32, device=device),
                torch.arange(resolution, dtype=torch.float32, device=device),
                indexing='ij',
            )
            grid_coords = torch.stack(coords, dim=-1)  # [D, H, W, 3]
            grid_flat = grid_coords.view(-1, 3)  # [D*H*W, 3]

            # Convert to device and float
            target_tensor = target_voxels.float().to(device)  # [N, 3]
            source_tensor = source_voxels.float().to(device)  # [N, 3]

            # Compute min distance to any target
            distances_to_targets = torch.cdist(grid_flat, target_tensor)  # [D*H*W, N]
            min_dist_to_target = distances_to_targets.min(dim=1)[0]  # [D*H*W]
            distance_map_to_target = min_dist_to_target.view(resolution, resolution, resolution)

            # Compute min distance to any source
            distances_to_sources = torch.cdist(grid_flat, source_tensor)  # [D*H*W, N]
            min_dist_to_source = distances_to_sources.min(dim=1)[0]  # [D*H*W]
            distance_map_to_source = min_dist_to_source.view(resolution, resolution, resolution)

            # Normalize
            distance_map_to_target = (distance_map_to_target / resolution / 0.6).clamp_max(1.0)
            distance_map_to_source = (distance_map_to_source / resolution / 0.6).clamp_max(1.0)

            # Extract crops for each pair
            target_distance_weights = []
            source_distance_weights = []

            for target_coords, source_coords in zip(target_coords_list, source_coords_list):
                if len(target_coords) == 0:
                    target_distance_weights.append(torch.tensor([], device=device))
                    source_distance_weights.append(torch.tensor([], device=device))
                    continue

                # Extract distance values at neighborhood coordinates
                target_coords_tensor = torch.tensor(target_coords, device=device, dtype=torch.long)
                source_coords_tensor = torch.tensor(source_coords, device=device, dtype=torch.long)

                d_to_target = distance_map_to_target[
                    target_coords_tensor[:, 0],
                    target_coords_tensor[:, 1],
                    target_coords_tensor[:, 2]
                ]  # [M]

                d_to_source = distance_map_to_source[
                    source_coords_tensor[:, 0],
                    source_coords_tensor[:, 1],
                    source_coords_tensor[:, 2]
                ]  # [M]

                target_distance_weights.append(d_to_target)
                source_distance_weights.append(d_to_source)

            return target_distance_weights, source_distance_weights

    def _find_common_neighborhoods(
        self,
        target_voxels: torch.Tensor,
        source_voxels: torch.Tensor,
        resolution: int,
        neighborhood_size: Optional[int] = None
    ):
        """Find common neighborhoods around target and source voxels.

        Computes the intersection of valid neighborhood bounds to ensure
        neighborhoods have the same shape and are within grid bounds.

        Based on drag_guidance.py _find_common_neighborhood().

        Args:
            target_voxels: [N, 3] target voxel coordinates
            source_voxels: [N, 3] source voxel coordinates
            resolution: Grid resolution

        Returns:
            target_coords_list: List[np.ndarray] of target neighborhood coordinates per pair
            source_coords_list: List[np.ndarray] of source neighborhood coordinates per pair
        """
        size = self.neighborhood_size if neighborhood_size is None else neighborhood_size
        half_size = size // 2
        num_pairs = len(target_voxels)

        target_coords_list = []
        source_coords_list = []

        for i in range(num_pairs):
            target_center = target_voxels[i].cpu().numpy().astype(int)
            source_center = source_voxels[i].cpu().numpy().astype(int)

            # Calculate relative bounds for target
            target_x_min_rel = max(-half_size, -target_center[0])
            target_x_max_rel = min(half_size + 1, resolution - target_center[0])
            target_y_min_rel = max(-half_size, -target_center[1])
            target_y_max_rel = min(half_size + 1, resolution - target_center[1])
            target_z_min_rel = max(-half_size, -target_center[2])
            target_z_max_rel = min(half_size + 1, resolution - target_center[2])

            # Calculate relative bounds for source
            source_x_min_rel = max(-half_size, -source_center[0])
            source_x_max_rel = min(half_size + 1, resolution - source_center[0])
            source_y_min_rel = max(-half_size, -source_center[1])
            source_y_max_rel = min(half_size + 1, resolution - source_center[1])
            source_z_min_rel = max(-half_size, -source_center[2])
            source_z_max_rel = min(half_size + 1, resolution - source_center[2])

            # Take intersection (most restrictive bounds)
            common_x_min_rel = max(target_x_min_rel, source_x_min_rel)
            common_x_max_rel = min(target_x_max_rel, source_x_max_rel)
            common_y_min_rel = max(target_y_min_rel, source_y_min_rel)
            common_y_max_rel = min(target_y_max_rel, source_y_max_rel)
            common_z_min_rel = max(target_z_min_rel, source_z_min_rel)
            common_z_max_rel = min(target_z_max_rel, source_z_max_rel)

            # Convert to absolute coordinates
            if (common_x_max_rel > common_x_min_rel and
                common_y_max_rel > common_y_min_rel and
                common_z_max_rel > common_z_min_rel):

                # Create coordinate arrays for the common neighborhood
                import numpy as np
                x_coords = np.arange(common_x_min_rel, common_x_max_rel)
                y_coords = np.arange(common_y_min_rel, common_y_max_rel)
                z_coords = np.arange(common_z_min_rel, common_z_max_rel)

                # Meshgrid to get all combinations
                xv, yv, zv = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')

                # Flatten and create coordinate list
                relative_coords = np.stack([xv.ravel(), yv.ravel(), zv.ravel()], axis=1)

                # Convert to absolute coordinates for target and source
                target_coords = target_center + relative_coords
                source_coords = source_center + relative_coords

                target_coords_list.append(target_coords)
                source_coords_list.append(source_coords)
            else:
                # Empty neighborhood
                import numpy as np
                target_coords_list.append(np.array([]).reshape(0, 3))
                source_coords_list.append(np.array([]).reshape(0, 3))

        return target_coords_list, source_coords_list

    def _extract_neighborhood_values(
        self,
        grid: torch.Tensor,
        coords_list: list
    ) -> list:
        """Extract values at neighborhood coordinates.

        Args:
            grid: [B, C, D, H, W] grid to extract from
            coords_list: List of [M, 3] coordinate arrays per neighborhood

        Returns:
            List of tensors with extracted values per neighborhood
        """
        neighborhoods = []

        for coords in coords_list:
            if len(coords) == 0:
                # Empty neighborhood
                if grid.shape[1] == 1:  # Voxel space
                    neighborhoods.append(torch.tensor([], device=grid.device))
                else:  # Feature space
                    neighborhoods.append(torch.tensor([], device=grid.device).reshape(0, grid.shape[1]))
                continue

            # Convert to tensor
            coords_tensor = torch.tensor(coords, device=grid.device, dtype=torch.long)

            # Extract values
            if grid.shape[1] == 1:  # Voxel space [B, 1, D, H, W]
                values = grid[
                    0, 0,
                    coords_tensor[:, 0],
                    coords_tensor[:, 1],
                    coords_tensor[:, 2]
                ]  # [M]
            else:  # Feature space [B, C, D, H, W]
                values = grid[
                    0, :,
                    coords_tensor[:, 0],
                    coords_tensor[:, 1],
                    coords_tensor[:, 2]
                ].T  # [M, C]

            neighborhoods.append(values)

        return neighborhoods

    def get_loss_space(self) -> str:
        return self.loss_space

    def _compute_voxel_template_loss(
        self,
        target_points: torch.Tensor,
        voxel_grid: torch.Tensor,
        config: Any
    ) -> LossComputation:
        """Compute loss to match voxel template pattern using neighborhood matching.

        Matches neighborhoods around target points to template neighborhoods.
        Based on drag_guidance.py _compute_vectorized_losses() voxel mode.

        Args:
            target_points: [N, 3] current target points in world coords
            voxel_grid: [B, 1, D, H, W] current voxel grid
            config: GuidanceConfig

        Returns:
            LossComputation
        """
        device = voxel_grid.device

        if self.template_source_neighborhoods is None:
            raise RuntimeError("Template not set up. Call setup_from_reference() first.")

        # Extract current target neighborhoods using pre-computed coordinates
        target_neighborhoods = self._extract_neighborhood_values(
            voxel_grid, self.template_target_coords
        )

        # Compute neighborhood matching loss and track guided voxels
        total_loss = torch.tensor(0.0, device=device)
        num_pairs = len(target_neighborhoods)
        valid_pairs = 0

        # Track which voxels are actually guided (sign-flipped)
        guided_masks = []
        # Track distance weights for visualization
        dweight_list = []

        for i in range(num_pairs):
            target_vals = target_neighborhoods[i]  # [M]
            source_vals = self.template_source_neighborhoods[i]  # [M]

            if len(target_vals) == 0 or len(source_vals) == 0:
                guided_masks.append(torch.zeros(0, dtype=torch.bool, device=device))
                dweight_list.append(torch.zeros(0, device=device))
                continue

            # Match drag_guidance.py: only penalize where signs differ
            sign_flipped = (target_vals.sign() * source_vals.sign()) < 0

            # Compute distance-based weights
            if self.use_distance_weighting:
                # Distance weights: (1 - d_to_target) * (1 - d_to_source)
                d_to_target = self.template_target_distance_weights[i]  # [M]
                d_to_source = self.template_source_distance_weights[i]  # [M]
                dweight = (1 - d_to_target) * (1 - d_to_source)  # [M]
                # Combine with sign flip: voxel mode applies sign flip to dweight
                loss_weights = sign_flipped * dweight
            else:
                # No distance weighting: uniform weight for sign-flipped voxels
                dweight = torch.ones_like(sign_flipped, dtype=torch.float32)
                loss_weights = sign_flipped * dweight

            # Store which voxels are guided (sign-flipped, regardless of distance weight)
            guided_masks.append(sign_flipped)
            # Store actual weights for visualization
            dweight_list.append(loss_weights)

            # L2 loss weighted by sign flip and distance
            pair_loss = ((target_vals - source_vals) ** 2 * loss_weights * 0.00001).sum()
            total_loss += pair_loss
            valid_pairs += 1

        # Average and scale (match drag_guidance.py scaling)
        if valid_pairs > 0:
            loss = (total_loss / valid_pairs)
        else:
            loss = torch.tensor(0.0, device=device)

        loss_dict = {
            'loss_drag': loss.item(),
            # "main_loss_name": "loss_drag",
            'num_valid_pairs': valid_pairs,
            'num_total_pairs': num_pairs,
        }

        # Store guided masks and weights for visualization
        source_info = {
            'method': 'template_voxel',
            'num_pairs': num_pairs,
            'num_valid_pairs': valid_pairs,
            'guided_masks': guided_masks,  # List of bool tensors per neighborhood
            'dweight_list': dweight_list  # List of weight tensors per neighborhood
        }

        return LossComputation(
            loss=loss,
            loss_dict=loss_dict,
            source_info=source_info
        )

    def _apply_translation_to_ss(self, ref_ss: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
        """Apply translation to ref_ss voxel grid.
        
        Args:
            ref_ss: [B, 1, D, H, W] voxel grid to translate
            translation: [3] translation vector (dz, dy, dx)
            
        Returns:
            translated_ss: [B, 1, D, H, W] translated voxel grid
        """
        translated_ss = ref_ss.clone()  # [B, 1, D, H, W]
        
        # Apply translation in each dimension
        dz, dy, dx = translation[0].item(), translation[1].item(), translation[2].item()
        
        # Translate along each axis
        # Z-axis (depth)
        if dz > 0:
            translated_ss = F.pad(translated_ss[:, :, :-int(dz), :, :], (0, 0, 0, 0, int(dz), 0), value=0)
        elif dz < 0:
            translated_ss = F.pad(translated_ss[:, :, int(-dz):, :, :], (0, 0, 0, 0, 0, int(-dz)), value=0)
        
        # Y-axis (height)
        if dy > 0:
            translated_ss = F.pad(translated_ss[:, :, :, :-int(dy), :], (0, 0, int(dy), 0, 0, 0), value=0)
        elif dy < 0:
            translated_ss = F.pad(translated_ss[:, :, :, int(-dy):, :], (0, 0, 0, int(-dy), 0, 0), value=0)
        
        # X-axis (width)
        if dx > 0:
            translated_ss = F.pad(translated_ss[:, :, :, :, :-int(dx)], (int(dx), 0, 0, 0, 0, 0), value=0)
        elif dx < 0:
            translated_ss = F.pad(translated_ss[:, :, :, :, int(-dx):], (0, int(-dx), 0, 0, 0, 0), value=0)
        
        return translated_ss

    def _compute_feature_template_loss(
        self,
        target_points: torch.Tensor,
        x_0: torch.Tensor,
        voxel_grid: torch.Tensor,
        config: Any,
        model: Any,
        decoder: Any,
        cond: Any,
        x_t: torch.Tensor,
        feature_extractor: Any,
        **kwargs
    ) -> LossComputation:
        """Compute loss to match feature template pattern using neighborhood matching.

        Matches neighborhoods in feature space (x0 latent).
        Based on drag_guidance.py _compute_vectorized_losses() feature mode.

        Args:
            target_points: [N, 3] current target points in world coords
            x_0: Predicted denoised state [B, C, D, H, W]
            voxel_grid: [B, 1, D, H, W] current voxel grid (unused)
            config: GuidanceConfig
            model: DiT model (unused)
            decoder: Voxel decoder (unused)
            cond: Conditioning (unused)
            x_t: Current x_t (unused)
            feature_extractor: Feature extractor (unused)
            **kwargs: Additional parameters (unused)

        Returns:
            LossComputation
        """
        device = x_0.device
        step_idx = kwargs.get('step_idx', None)
        if self.template_source_neighborhoods is None:
            raise RuntimeError("Template not set up. Call setup_from_reference() first.")

        num_pairs = len(self.target_voxels_coords_feat) if hasattr(self, 'target_voxels_coords_feat') else len(self.target_voxels_coords)
        if not self._feature_debug_header_printed:
            print(
                "[TemplateLoss][FeatureDebug] "
                f"ref_source={self.feature_ref_source} "
                f"use_translation={self.feature_use_translation} "
                f"feature_loss_type={self.feature_loss_type} "
                f"num_pairs={num_pairs}"
            )
            self._feature_debug_header_printed = True
        source_x0_list = []
        if self.feature_ref_source == 'latent':
            if self.feature_use_translation:
                raise ValueError(
                    "feature_ref_source='latent' does not support feature_use_translation=True. "
                    "Use --disable_feature_translation for latent reference mode."
                )
            if self.template_data is None:
                raise RuntimeError("Template latent grid is missing. Call setup_from_reference() first.")
            print(
                "[TemplateLoss][FeatureDebug] "
                f"step={step_idx} mode=latent-no-translation "
                f"template_data_shape={tuple(self.template_data.shape)}"
            )
            source_x0_list = [self.template_data for _ in range(num_pairs)]
        else:
            if self.encoder is None:
                raise RuntimeError("feature_ref_source='encoder' requires encoder to be set in TemplateLoss.")
            ref_ss = self.ref_ss
            if ref_ss is None:
                raise RuntimeError("Reference occupancy (ref_ss) is missing. Call setup_from_reference() first.")
            # Prepare binary occupancy (float 0/1) for encoder inputs
            ref_ss_binary = (torch.sigmoid(ref_ss) >= 0.5).float()
            if self.feature_use_translation:
                # Keep legacy implementation as-is for default behavior.
                downsampling_factor = 4
                relative_target_coords = self.target_voxels_coords % downsampling_factor
                relative_source_coords = self.source_voxels_coords % downsampling_factor
                translation_source2target = relative_target_coords - relative_source_coords
                first_translation = translation_source2target[0].tolist() if len(translation_source2target) > 0 else None
                print(
                    "[TemplateLoss][FeatureDebug] "
                    f"step={step_idx} mode=encoder-with-translation "
                    f"downsampling_factor={downsampling_factor} "
                    f"first_translation={first_translation}"
                )
                translated_ss_list = []  # Keep for compatibility / debugging parity
                for i in range(len(translation_source2target)):
                    translation = translation_source2target[i]  # [3] (dz, dy, dx)
                    translated_ss_binary = self._apply_translation_to_ss(ref_ss_binary, translation)
                    translated_ss_list.append(translated_ss_binary)
                    translated_x0 = self.encoder(translated_ss_binary)
                    source_x0_list.append(translated_x0)
            else:
                print(
                    "[TemplateLoss][FeatureDebug] "
                    f"step={step_idx} mode=encoder-no-translation "
                    f"ref_ss_binary_shape={tuple(ref_ss_binary.shape)}"
                )
                encoded_ref_x0 = self.encoder(ref_ss_binary)
                source_x0_list = [encoded_ref_x0 for _ in range(num_pairs)]
            print(f"length of guided_x0_list: {len(source_x0_list)}")

        total_loss = torch.tensor(0.0, device=device)
        valid_pairs = 0

        # Prepare voxel-space neighborhoods for visualization
        voxel_resolution = self.ref_ss.shape[-1]
        # neighborhood_size = max(1, self.neighborhood_size // 4)
        target_coords_vox_list, source_coords_vox_list = self._find_common_neighborhoods(
            self.target_voxels_coords, self.source_voxels_coords, voxel_resolution, neighborhood_size=self.neighborhood_size
        )
        for i in range(num_pairs):
            target_coords = self.template_target_coords[i]   # [M,3]
            source_coords = self.template_source_coords[i]   # [M,3]
            source_aligned_x0 = source_x0_list[i]  # [B, C, D, H, W]

            # Create mixed version: replace target_coords values with source_coords values
            mixed_x0 = source_aligned_x0.clone()
            
            # Get feature values at source coordinates
            source_feature_vals = self._extract_neighborhood_values(source_aligned_x0, [source_coords])[0]
            # Replace target coordinates with source feature values
            for j, tgt_coord in enumerate(target_coords):
                if j < len(source_feature_vals):
                    z, y, x = int(tgt_coord[0]), int(tgt_coord[1]), int(tgt_coord[2])
                    if (0 <= z < mixed_x0.shape[2] and 0 <= y < mixed_x0.shape[3] and 0 <= x < mixed_x0.shape[4]):
                        mixed_x0[0, :, z, y, x] = source_feature_vals[j]

            # Extract neighborhoods as [M, C]
            source_vals = self._extract_neighborhood_values(source_aligned_x0, [source_coords])[0]
            target_vals = self._extract_neighborhood_values(x_0, [target_coords])[0]

            # Compute loss based on feature_loss_type
            if self.feature_loss_type == 'l2':
                # L2 loss: sum of squared differences over channels
                if self.use_distance_weighting:
                    d_to_target = self.template_target_distance_weights[i]
                    d_to_source = self.template_source_distance_weights[i]
                    dweight = (1 - d_to_target) * (1 - d_to_source)  # [M]
                    # L2 over channels, then weight per-voxel
                    l2_per_voxel = (target_vals - source_vals).pow(2).sum(dim=1)  # [M]
                    pair_loss = (l2_per_voxel * dweight).sum()
                else:
                    pair_loss = (target_vals - source_vals).pow(2).sum()
            elif self.feature_loss_type == 'cosine':
                # Cosine similarity loss: 1 - cosine_similarity
                # Normalize features
                target_norm = F.normalize(target_vals, dim=1)  # [M, C]
                source_norm = F.normalize(source_vals, dim=1)  # [M, C]
                # Compute cosine similarity per voxel: dot product of normalized features
                cosine_sim = (target_norm * source_norm).sum(dim=1)  # [M]
                # Convert to loss: 1 - cosine_similarity (ranges from 0 to 2)
                cosine_loss_per_voxel = 1.0 - cosine_sim  # [M]
                
                if self.use_distance_weighting:
                    d_to_target = self.template_target_distance_weights[i]
                    d_to_source = self.template_source_distance_weights[i]
                    dweight = (1 - d_to_target) * (1 - d_to_source)  # [M]
                    pair_loss = (cosine_loss_per_voxel * dweight).sum()
                else:
                    pair_loss = cosine_loss_per_voxel.sum()
            else:
                raise ValueError(f"Unknown feature_loss_type: {self.feature_loss_type}")
            
            # pair_loss = pair_loss / num_pairs
            total_loss = total_loss + pair_loss
            valid_pairs += 1
            print(f"pair_loss: {pair_loss}")
            print(f"total_loss: {total_loss}")

        # Normalize by number of valid pairs (consistent with drag_guidance.py)
        if valid_pairs > 0:
            loss = total_loss / valid_pairs
        else:
            loss = total_loss
        

        loss_dict = {
            'template_feature_loss': loss,
            'num_valid_pairs': torch.tensor(valid_pairs, device=device),
            'num_total_pairs': torch.tensor(num_pairs, device=device)
        }

        source_info = {
            'method': f'template_feature_{self.feature_loss_type}_single_voxel',
            'num_pairs': num_pairs,
            'num_valid_pairs': valid_pairs,
        }

        return LossComputation(
            loss=loss,
            loss_dict=loss_dict,
            source_info=source_info
        )

    def _extract_voxel_values(
        self,
        voxel_grid: torch.Tensor,
        voxel_indices: torch.Tensor
    ) -> torch.Tensor:
        """Extract occupancy values at voxel locations.

        Args:
            voxel_grid: [B, 1, D, H, W]
            voxel_indices: [N, 3] voxel coordinates

        Returns:
            values: [N] occupancy values
        """
        D, H, W = voxel_grid.shape[2:]
        voxel_indices = voxel_indices.long()
        voxel_indices[:, 0] = voxel_indices[:, 0].clamp(0, D - 1)
        voxel_indices[:, 1] = voxel_indices[:, 1].clamp(0, H - 1)
        voxel_indices[:, 2] = voxel_indices[:, 2].clamp(0, W - 1)

        values = voxel_grid[
            0, 0,
            voxel_indices[:, 0],
            voxel_indices[:, 1],
            voxel_indices[:, 2]
        ]
        return values

    def _extract_feature_values(
        self,
        features: torch.Tensor,
        voxel_indices: torch.Tensor
    ) -> torch.Tensor:
        """Extract feature vectors at voxel locations.

        Args:
            features: [B, C, D, H, W]
            voxel_indices: [N, 3] voxel coordinates

        Returns:
            feature_vectors: [N, C]
        """
        D, H, W = features.shape[2:]
        voxel_indices = voxel_indices.long()
        voxel_indices[:, 0] = voxel_indices[:, 0].clamp(0, D - 1)
        voxel_indices[:, 1] = voxel_indices[:, 1].clamp(0, H - 1)
        voxel_indices[:, 2] = voxel_indices[:, 2].clamp(0, W - 1)

        feature_vectors = features[
            0, :,
            voxel_indices[:, 0],
            voxel_indices[:, 1],
            voxel_indices[:, 2]
        ].T  # [N, C]

        return feature_vectors

    def _compute_pairwise_voxel_loss(
        self,
        current_values: torch.Tensor,
        template_values: torch.Tensor
    ) -> torch.Tensor:
        """Compute pairwise L2 loss between current and template occupancy.

        Args:
            current_values: [N]
            template_values: [M]

        Returns:
            pairwise_loss: [N, M]
        """
        # Expand to [N, M] and compute L2 distance
        current_expanded = current_values.unsqueeze(1)  # [N, 1]
        template_expanded = template_values.unsqueeze(0)  # [1, M]

        pairwise_loss = (current_expanded - template_expanded) ** 2  # [N, M]
        return pairwise_loss

    def _compute_pairwise_feature_loss(
        self,
        current_features: torch.Tensor,
        template_features: torch.Tensor
    ) -> torch.Tensor:
        """Compute pairwise cosine similarity loss.

        Loss formula: 1 / (0.5 * cos_sim + 0.5)

        Args:
            current_features: [N, C]
            template_features: [M, C]

        Returns:
            pairwise_loss: [N, M]
        """
        # Normalize features
        current_norm = F.normalize(current_features, dim=1)  # [N, C]
        template_norm = F.normalize(template_features, dim=1)  # [M, C]

        # Compute cosine similarity: [N, M]
        cos_sim = torch.mm(current_norm, template_norm.T)  # [N, M]

        # Apply loss formula
        pairwise_loss = 1.0 / (0.5 * cos_sim + 0.5)  # [N, M]

        return pairwise_loss

    def _extract_features(
        self,
        x_0: torch.Tensor,
        voxel_indices: torch.Tensor,
        feature_config: Any,
        model: Any,
        decoder: Any,
        cond: Any,
        x_t: torch.Tensor,
        feature_extractor: Any
    ) -> torch.Tensor:
        """Extract features based on feature_config.

        IMPORTANT: x_0 is ALWAYS x0 (compute_loss always receives x0).
        For x_t feature extraction, x_t is passed as explicit parameter.

        Args:
            x_0: Predicted denoised state [B, C, D, H, W]
            voxel_indices: [N, 3] voxel coordinates to extract features at
            feature_config: FeatureConfig specifying where to extract features from
            model: DiT model
            decoder: Voxel decoder
            cond: Conditioning for model
            x_t: Current x_t (for x_t feature extraction)
            feature_extractor: Feature extractor for DiT intermediate features

        Returns:
            features: [N, C] feature vectors at specified locations
        """
        if feature_config is None:
            raise ValueError("feature_config required for feature extraction")

        if feature_config.feature_source == 'x0':
            # Extract features from x0 latent space
            # x_0 is already x0
            return self._extract_feature_values(x_0, voxel_indices)

        elif feature_config.feature_source == 'xt':
            # Extract features from x_t (noisy state)
            if x_t is None:
                raise ValueError("x_t required for xt feature extraction")
            return self._extract_feature_values(x_t, voxel_indices)

        elif feature_config.feature_source == 'dit_intermediate':
            # Extract from DiT model intermediate layer
            # Use x0 as input to feature extractor
            if feature_extractor is None:
                raise ValueError("feature_extractor required for dit_intermediate features")

            # Call feature extractor: (x0, model, layer_name, voxel_indices) -> features
            features = feature_extractor(x_0, model, feature_config.dit_layer, voxel_indices)
            return features

        else:
            raise ValueError(f"Unknown feature_source: {feature_config.feature_source}")

    def _create_visualization_dict(
        self,
        voxel_grid: torch.Tensor,
        target_points: torch.Tensor,
        config: Any,
        decoder: Any,
        x_0: torch.Tensor,
        loss_source_info: Dict[str, Any] = None,
        reference_x_0_current: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """Create visualization dictionary for template matching guidance.

        Based on drag_guidance.py _create_visualization_dict().
        Shows target and source neighborhoods being matched.

        Args:
            voxel_grid: [B, 1, D, H, W] current voxel grid
            target_points: [N, 3] target points in world coords
            config: GuidanceConfig
            decoder: Voxel decoder
            x_0: Predicted x_0 [B, C, D, H, W]
            loss_source_info: Source info from loss computation (contains guided_masks)
            reference_x_0_current: Current reference x_0 [B, C, D, H, W] from reference trajectory
                                   at this timestep (optional, falls back to final template)

        Returns:
            Dict with visualization data compatible with VoxelVisualizer
        """
        from ..utils.voxel_ops import voxel_to_world, find_occupied_voxels
        import numpy as np

        B = voxel_grid.shape[0]
        resolution = voxel_grid.shape[-1]
        bounds = config.voxel_bounds

        # Decode reference x0 to get reference voxels for visualization
        # Use current timestep's reference if available, otherwise fall back to final template
        with torch.no_grad():
            if reference_x_0_current is not None:
                # Use current timestep's reference x0 for visualization
                if self.loss_space == 'voxel':
                    # reference_x_0_current should already be decoded voxels
                    # But it's actually x0 latent, need to decode
                    ss_ref = decoder(reference_x_0_current)
                else:
                    ss_ref = decoder(reference_x_0_current)  # Decode from x0
            else:
                # Fall back to template (final reference)
                if self.loss_space == 'voxel':
                    ss_ref = self.template_data  # Already voxel grid
                else:
                    ss_ref = decoder(self.template_data)  # Decode from x0

        # Convert target points to numpy
        if isinstance(target_points, torch.Tensor):
            target_points_np = target_points.detach().cpu().numpy()
        else:
            target_points_np = target_points

        # Base dict structure (matches drag_guidance.py format)
        viz_dict = {
            'target_point': target_points_np,
            'occupied_pred_voxels_world': [],
            'occupied_pred_voxels_occ': [],
            'occupied_guided_voxels_world': [],
            'occupied_guided_voxels_occ': [],
            'slice_guided_voxels_z0': [],
            'slice_pred_voxels_z0': [],
            'edit_target_voxels_world': [],
            'edit_target_voxels_occ': [],
            'edit_target_voxels_guide': [],
            'edit_target_voxels_dweight': [],
            'edit_source_voxels_world': [],
            'edit_source_voxels_occ': [],
            'edit_source_voxels_guide': [],
            'edit_source_voxels_dweight': [],
        }

        # Process each batch
        for b in range(B):
            # Add occupied voxels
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

                viz_dict['occupied_guided_voxels_world'].append(occupied_world)
                viz_dict['occupied_guided_voxels_occ'].append(occupied_occ)
            else:
                viz_dict['occupied_guided_voxels_world'].append(np.array([]).reshape(0, 3))
                viz_dict['occupied_guided_voxels_occ'].append(np.array([]))

            occupied_voxels_pred = find_occupied_voxels(ss_ref[b:b+1], threshold=0.0)
            if len(occupied_voxels_pred) > 0:
                occupied_world_pred = voxel_to_world(
                    occupied_voxels_pred.cpu().numpy(), resolution, bounds
                )
                occupied_occ_pred = ss_ref[
                    b, 0,
                    occupied_voxels_pred[:, 0],
                    occupied_voxels_pred[:, 1],
                    occupied_voxels_pred[:, 2]
                ].detach().cpu().numpy()

                viz_dict['occupied_pred_voxels_world'].append(occupied_world_pred)
                viz_dict['occupied_pred_voxels_occ'].append(occupied_occ_pred)
            else:
                viz_dict['occupied_pred_voxels_world'].append(np.array([]).reshape(0, 3))
                viz_dict['occupied_pred_voxels_occ'].append(np.array([]))

            # Add slice visualization
            viz_dict['slice_guided_voxels_z0'].append(
                voxel_grid[b, 0, :, :, resolution // 2].detach().cpu().numpy()
            )
            viz_dict['slice_pred_voxels_z0'].append(
                ss_ref[b, 0, :, :, resolution // 2].detach().cpu().numpy()
            )

            # Add edit neighborhoods visualization
            # Get guided masks and dweights from loss computation if available
            guided_masks = None
            dweight_list = None
            if loss_source_info is not None:
                if 'guided_masks' in loss_source_info:
                    guided_masks = loss_source_info['guided_masks']
                if 'dweight_list' in loss_source_info:
                    dweight_list = loss_source_info['dweight_list']

            # Process target neighborhoods per pair
            target_world_all = []
            target_occ_all = []
            target_guide_world_all = []
            target_dweight_all = []

            for pair_idx, coords_list in enumerate(self.template_target_coords):
                if len(coords_list) == 0:
                    continue

                # Convert coords to world space
                target_world = voxel_to_world(coords_list, resolution, bounds)

                # Extract occupancy
                coords_tensor = torch.tensor(coords_list, device=voxel_grid.device, dtype=torch.long)
                target_occ = voxel_grid[
                    b, 0,
                    coords_tensor[:, 0],
                    coords_tensor[:, 1],
                    coords_tensor[:, 2]
                ].detach().cpu()

                # Filter to occupied voxels for world/occ
                occ_mask = target_occ > 0
                if occ_mask.any():
                    target_world_all.append(target_world[occ_mask.numpy()])
                    target_occ_all.append(target_occ[occ_mask].numpy())

                # For guide/dweight: use guided_mask (sign-flipped voxels) and actual weights
                if guided_masks is not None and pair_idx < len(guided_masks):
                    guided_mask = guided_masks[pair_idx]  # Bool tensor [M]
                    if guided_mask.any():
                        target_guide_world_all.append(target_world[guided_mask.cpu().numpy()])
                        # Use actual distance weights if available, otherwise use 1s
                        if dweight_list is not None and pair_idx < len(dweight_list):
                            dweights = dweight_list[pair_idx]  # [M] tensor with weights
                            # Extract weights for guided voxels
                            target_dweight_all.append(dweights[guided_mask].cpu().numpy())
                        else:
                            target_dweight_all.append(np.ones(guided_mask.sum().item()))

            # Concatenate all pairs
            if target_world_all:
                viz_dict['edit_target_voxels_world'].append(np.concatenate(target_world_all, axis=0))
                viz_dict['edit_target_voxels_occ'].append(np.concatenate(target_occ_all, axis=0))
            else:
                viz_dict['edit_target_voxels_world'].append(np.array([]).reshape(0, 3))
                viz_dict['edit_target_voxels_occ'].append(np.array([]))

            if target_guide_world_all:
                viz_dict['edit_target_voxels_guide'].append(np.concatenate(target_guide_world_all, axis=0))
                viz_dict['edit_target_voxels_dweight'].append(np.concatenate(target_dweight_all, axis=0))
            else:
                viz_dict['edit_target_voxels_guide'].append(np.array([]).reshape(0, 3))
                viz_dict['edit_target_voxels_dweight'].append(np.array([]))

            # Add source neighborhoods from template
            # Process source neighborhoods per pair (same structure as target)
            source_world_all = []
            source_occ_all = []
            source_guide_world_all = []
            source_dweight_all = []

            for pair_idx, coords_list in enumerate(self.template_source_coords):
                if len(coords_list) == 0:
                    continue

                # Convert coords to world space
                source_world = voxel_to_world(coords_list, resolution, bounds)

                # Extract occupancy from template
                coords_tensor = torch.tensor(coords_list, device=ss_ref.device, dtype=torch.long)
                source_occ = ss_ref[
                    b, 0,
                    coords_tensor[:, 0],
                    coords_tensor[:, 1],
                    coords_tensor[:, 2]
                ].detach().cpu()

                # Filter to occupied voxels for world/occ
                occ_mask = source_occ > 0
                if occ_mask.any():
                    source_world_all.append(source_world[occ_mask.numpy()])
                    source_occ_all.append(source_occ[occ_mask].numpy())

                # For guide/dweight: use guided_mask (same as target, sign-flipped voxels) and actual weights
                if guided_masks is not None and pair_idx < len(guided_masks):
                    guided_mask = guided_masks[pair_idx]  # Bool tensor [M]
                    if guided_mask.any():
                        source_guide_world_all.append(source_world[guided_mask.cpu().numpy()])
                        # Use actual distance weights if available, otherwise use 1s
                        if dweight_list is not None and pair_idx < len(dweight_list):
                            dweights = dweight_list[pair_idx]  # [M] tensor with weights
                            # Extract weights for guided voxels
                            source_dweight_all.append(dweights[guided_mask].cpu().numpy())
                        else:
                            source_dweight_all.append(np.ones(guided_mask.sum().item()))

            # Concatenate all pairs
            if source_world_all:
                viz_dict['edit_source_voxels_world'].append(np.concatenate(source_world_all, axis=0))
                viz_dict['edit_source_voxels_occ'].append(np.concatenate(source_occ_all, axis=0))
            else:
                viz_dict['edit_source_voxels_world'].append(np.array([]).reshape(0, 3))
                viz_dict['edit_source_voxels_occ'].append(np.array([]))

            if source_guide_world_all:
                viz_dict['edit_source_voxels_guide'].append(np.concatenate(source_guide_world_all, axis=0))
                viz_dict['edit_source_voxels_dweight'].append(np.concatenate(source_dweight_all, axis=0))
            else:
                viz_dict['edit_source_voxels_guide'].append(np.array([]).reshape(0, 3))
                viz_dict['edit_source_voxels_dweight'].append(np.array([]))

        return viz_dict
