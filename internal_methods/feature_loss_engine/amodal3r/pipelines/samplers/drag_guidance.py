"""
Drag-based guidance implementation inspired by MVDrag3D for sparse structure flow models.

This module implements a dragging-based editing approach where we:
1. Run an unguided denoising step first to get a reference x_t
2. For each target point, find the nearest occupied voxel in the decoded structure from predicted x_0
3. Encourage feature similarity between target neighborhood in guided x_t and source neighborhood in original x_t
4. Preserve unedited regions by encouraging guided x_t to match original x_t in non-edit areas
5. Use MVDrag3D's loss formulation: 1/(0.5*cos(guided, original.detached()) + 0.5)
6. Parallelize processing for multiple target points
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict, List, Any, Tuple

from .voxel_guidance import _world_to_voxel, _voxel_to_world, _find_occupied_voxels


class DragGuidance:
    """Drag-based guidance for sparse structure flow models."""
    
    def __init__(self, neighborhood_size: int = 3, 
                 feature_weight: float = 1.0,
                 content_preservation_weight: float = 1.0,
                 use_feature_supervision: bool = False,
                 source_occupancy_penalty_weight: float = 0.0, 
                 loss_as_mean: bool = False,
                 penalty_shrink_only: bool = False,
                 encoder: Optional[Any] = None):
        self.name = "drag"
        self.neighborhood_size = neighborhood_size
        self.feature_weight = feature_weight
        self.content_preservation_weight = content_preservation_weight
        self.use_feature_supervision = use_feature_supervision
        self.source_occupancy_penalty_weight = source_occupancy_penalty_weight
        self.loss_as_mean = loss_as_mean
        self.penalty_shrink_only = penalty_shrink_only
        self.encoder = encoder
        
        # Store fixed source points from unguided path
        self.fixed_drag_info = None

    def _rebuild_voxel_drag_info_from_anchors(
        self,
        device: torch.device,
        target_voxels: np.ndarray,          # (N,3) int
        source_anchor_voxels: np.ndarray,   # (N,3) int
        resolution: int,
    ) -> Dict[str, Any]:
        """
        Recompute ALL voxel-mode fields that drag voxel loss uses, given explicit source anchors.

        This is the missing link in old dynamic anchors:
        - loss reads edit_target_voxels_coord/edit_source_voxels_coord/content_voxels_coord + d_to_* maps
        - so after anchors update, we must rebuild those fields using the NEW anchors.
        """
        # 1) pairwise common neighborhoods in voxel space (64^3)
        target_masks_voxel, source_masks_voxel = self._find_common_neighborhood(
            target_voxels, source_anchor_voxels, resolution
        )

        # 2) union edit mask -> content mask
        all_edit_mask_voxel = (target_masks_voxel | source_masks_voxel).any(dim=0)
        content_mask_voxel = ~all_edit_mask_voxel

        edit_target_voxels_coord: List[List[List[int]]] = []
        edit_source_voxels_coord: List[List[List[int]]] = []

        for i in range(len(target_voxels)):
            tgt_coords = torch.nonzero(target_masks_voxel[i], as_tuple=False).cpu().numpy()
            src_coords = torch.nonzero(source_masks_voxel[i], as_tuple=False).cpu().numpy()
            edit_target_voxels_coord.append(tgt_coords.tolist())
            edit_source_voxels_coord.append(src_coords.tolist())

        content_voxels_coord = torch.nonzero(content_mask_voxel, as_tuple=False).cpu().numpy().tolist()

        # 3) distance maps (same normalization as _compute_fixed_drag_info)
        d_to_target_map_voxels, d_to_source_map_voxels = self._calculate_distance_map(
            target_voxels, source_anchor_voxels, resolution, device=device
        )
        d_to_target_map_voxels = (d_to_target_map_voxels / 0.6).clamp_max(1.0)
        d_to_source_map_voxels = (d_to_source_map_voxels / 0.6).clamp_max(1.0)

        # 4) non-overlapping source coords for occupancy penalty (same as _compute_fixed_drag_info)
        if self.penalty_shrink_only:
            voxel_center = np.array([resolution / 2, resolution / 2, resolution / 2], dtype=np.float32)

            shrink_source_coords = []
            shrink_target_coords = []
            for i, (tgt_list, src_list) in enumerate(zip(edit_target_voxels_coord, edit_source_voxels_coord)):
                if tgt_list and src_list and i < len(target_voxels) and i < len(source_anchor_voxels):
                    target_center_dist = np.linalg.norm(target_voxels[i] - voxel_center)
                    source_center_dist = np.linalg.norm(source_anchor_voxels[i] - voxel_center)
                    if source_center_dist > target_center_dist:
                        shrink_source_coords.extend(src_list)
                        shrink_target_coords.extend(tgt_list)

            all_source_coords = shrink_source_coords
            all_target_coords = shrink_target_coords
        else:
            all_source_coords = []
            for src_list in edit_source_voxels_coord:
                if src_list:
                    all_source_coords.extend(src_list)

            all_target_coords = []
            for tgt_list in edit_target_voxels_coord:
                if tgt_list:
                    all_target_coords.extend(tgt_list)

        non_overlapping_source_coords = []
        if all_source_coords:
            source_set = set(tuple(c) for c in all_source_coords)
            target_set = set(tuple(c) for c in all_target_coords)
            non_overlapping_source_coords = list(source_set - target_set)

        return {
            "edit_target_voxels_coord": edit_target_voxels_coord,
            "edit_source_voxels_coord": edit_source_voxels_coord,
            "content_voxels_coord": content_voxels_coord,
            "non_overlapping_source_voxels_coord": non_overlapping_source_coords,
            "d_to_target_map_voxels": d_to_target_map_voxels,
            "d_to_source_map_voxels": d_to_source_map_voxels,
            "target_voxels": target_voxels,
        }
    
    def _rebuild_feature_drag_info_from_anchors(
        self,
        device: torch.device,
        target_voxels: np.ndarray,          # (N,3) voxel @64
        source_anchor_voxels: np.ndarray,   # (N,3) voxel @64
        voxel_resolution: int,
        feature_resolution: int = 16,
    ) -> Dict[str, Any]:
        """
        Recompute ALL feature-mode fields that drag feature loss uses, given UPDATED voxel anchors.

        We:
          1) map target/source from voxel(64) -> feature(16)
          2) rebuild paired neighborhoods in feature space so counts match
          3) rebuild content coords + feature distance maps
        """
        scale = float(feature_resolution) / float(voxel_resolution)

        target_feat = np.clip((target_voxels * scale).astype(np.int32), 0, feature_resolution - 1)
        source_feat = np.clip((source_anchor_voxels * scale).astype(np.int32), 0, feature_resolution - 1)

        target_masks_feat, source_masks_feat = self._find_common_neighborhood(
            target_feat, source_feat, feature_resolution
        )

        all_edit_mask_feat = (target_masks_feat | source_masks_feat).any(dim=0)
        content_mask_feat = ~all_edit_mask_feat

        edit_target_features_coord: List[List[List[int]]] = []
        edit_source_features_coord: List[List[List[int]]] = []

        for i in range(len(target_feat)):
            tgt_coords = torch.nonzero(target_masks_feat[i], as_tuple=False).cpu().numpy()
            src_coords = torch.nonzero(source_masks_feat[i], as_tuple=False).cpu().numpy()
            edit_target_features_coord.append(tgt_coords.tolist())
            edit_source_features_coord.append(src_coords.tolist())

        content_features_coord = torch.nonzero(content_mask_feat, as_tuple=False).cpu().numpy().tolist()

        d_to_target_map_feat, d_to_source_map_feat = self._calculate_distance_map(
            target_feat.astype(np.int32),
            source_feat.astype(np.int32),
            feature_resolution,
            device=device,
        )
        d_to_target_map_feat = (d_to_target_map_feat / 0.6).clamp_max(1.0)
        d_to_source_map_feat = (d_to_source_map_feat / 0.6).clamp_max(1.0)

        return {
            "edit_target_features_coord": edit_target_features_coord,
            "edit_source_features_coord": edit_source_features_coord,
            "content_features_coord": content_features_coord,
            "d_to_target_map_features": d_to_target_map_feat,
            "d_to_source_map_features": d_to_source_map_feat,
        }


    def maybe_update_source_anchors_from_ss(self, *args, **kwargs):
        """
        Phase1 dynamic anchors entrypoint.

        NOTE:
        The actual implementation currently lives as a module-level function
        `maybe_update_source_anchors_from_ss(self, ...)` below.
        This wrapper makes it accessible as a real instance method, so callers can do:
            self._drag_strategy.maybe_update_source_anchors_from_ss(...)
        """
        return maybe_update_source_anchors_from_ss(self, *args, **kwargs)
        
    def _build_ref_x_align_feature(self,
                                   guided_x_feat: torch.Tensor,
                                   ref_x_feat: torch.Tensor,
                                   decoder: Optional[Any],
                                   drag_guidance_info: Dict) -> torch.Tensor:
        """Build ref_x_align for feature mode by decoding to voxel SS, shifting in a 4^3 kernel, and re-encoding.

        Steps:
          1) decode guided_x_feat/ref_x_feat to voxel occupancy (64^3)
          2) compute relative offset between source(center of source neighborhood) and target(center of target neighborhood) within the 4^3 kernel
          3) shift ref voxel grid accordingly (pad zeros / crop overflow) to align source->target
          4) encode shifted voxel SS back to feature space using self.encoder
        """
        # Fallback: if decoder/encoder is unavailable, return original ref_x_feat
        if decoder is None or getattr(self, 'encoder', None) is None:
            if getattr(self, 'encoder', None) is None:
                print(f"[WARNING] No encoder found for drag guidance")
            if decoder is None:
                print(f"[WARNING] No decoder found for drag guidance")
            return ref_x_feat

        # 1) decode to voxel occupancy grids
        with torch.no_grad():
            # Ensure inputs are in shape [N, C, D, H, W]
            guided_ss = decoder(guided_x_feat)
            ref_ss = decoder(ref_x_feat)

        # 2) compute integer shift within 4^3 kernel
        # use first batch and the first pair of neighborhoods to estimate shift
        info0 = drag_guidance_info
        # Prefer feature-space centers if available; otherwise fall back to voxel
        tgt_list = info0.get('edit_target_voxels_coord', [])
        src_list = info0.get('edit_source_voxels_coord', [])
        src_list_features = info0.get('edit_source_features_coord', [])
        
        if len(tgt_list) == 0 or len(src_list) == 0:
            print(f"[WARNING] No target or source voxels found in drag guidance info")
            return ref_x_feat
        
        tgt_coords = np.array(tgt_list[0])  # [N,3]
        src_coords = np.array(src_list[0])
        
        if tgt_coords.size == 0 or src_coords.size == 0:
            return ref_x_feat

        # take centers
        tgt_center = tgt_coords.mean(axis=0)
        src_center = src_coords.mean(axis=0)
        # kernel scale 4 between 64^3 and 16^3; compute shift in voxel units
        scale = 4.0
        shift_vox = (tgt_center - src_center) * scale
        shift_vox = np.round(shift_vox).astype(int)

        # 3) shift ref_ss tensor by integer voxel offset (z,y,x)
        ref_shifted = self._shift_3d(ref_ss, tuple(shift_vox.tolist()))

        # 4) encode back to feature space
        with torch.no_grad():
            ref_x_align = self.encoder(ref_shifted, sample_posterior=False)
            
        return ref_x_align

    @staticmethod
    def _shift_3d(ss: torch.Tensor, shift_zyx: Tuple[int, int, int]) -> torch.Tensor:
        """Shift a voxel grid [N,1,64,64,64] by integer (dz,dy,dx) with zero padding and crop overflow."""
        dz, dy, dx = shift_zyx
        n, c, d, h, w = ss.shape
        out = torch.zeros_like(ss)
        z_src = slice(max(0, -dz), min(d, d - dz))
        y_src = slice(max(0, -dy), min(h, h - dy))
        x_src = slice(max(0, -dx), min(w, w - dx))
        z_dst = slice(max(0, dz), min(d, d + dz))
        y_dst = slice(max(0, dy), min(h, h + dy))
        x_dst = slice(max(0, dx), min(w, w + dx))
        out[:, :, z_dst, y_dst, x_dst] = ss[:, :, z_src, y_src, x_src]
        return out
    def find_nearest_occupied_voxels_vectorized(self, target_voxels: np.ndarray, occupied_coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Find the nearest occupied voxel for multiple target points in parallel.
        
        Args:
            target_voxels: target voxel coordinates [N, 3]
            occupied_coords: occupied voxel coordinates [M, 3]
            
        Returns:
            (nearest_voxels [N, 3], distances [N])
        """
        if len(occupied_coords) == 0:
            return target_voxels, np.zeros(len(target_voxels))
        
        # Vectorized distance computation: [N, M]
        target_tensor = torch.tensor(target_voxels, dtype=torch.float32)
        occupied_tensor = torch.tensor(occupied_coords, dtype=torch.float32)
        distances = torch.cdist(target_tensor, occupied_tensor, p=2)  # [N, M]
        
        # Find nearest for each target
        nearest_indices = torch.argmin(distances, dim=1)  # [N]
        nearest_distances = torch.gather(distances, 1, nearest_indices.unsqueeze(1)).squeeze(1)  # [N]
        nearest_voxels = occupied_coords[nearest_indices.numpy()]  # [N, 3]
        
        return nearest_voxels, nearest_distances.numpy()

    def create_neighborhood_masks_vectorized(self, center_voxels: np.ndarray, neighborhood_size: int = 3, 
                                           resolution: int = 64) -> torch.Tensor:
        """Create 3D masks for neighborhoods around multiple center voxels in parallel.
        
        Args:
            center_voxels: center voxel coordinates [N, 3]
            neighborhood_size: size of the neighborhood (e.g., 3 for 3x3x3)
            resolution: voxel grid resolution
            
        Returns:
            masks: boolean tensor of shape [N, resolution, resolution, resolution]
        """
        N = len(center_voxels)
        masks = torch.zeros((N, resolution, resolution, resolution), dtype=torch.bool)
        
        half_size = neighborhood_size // 2
        
        for i, center_voxel in enumerate(center_voxels):
            x_min = max(0, center_voxel[0] - half_size)
            x_max = min(resolution, center_voxel[0] + half_size + 1)
            y_min = max(0, center_voxel[1] - half_size)
            y_max = min(resolution, center_voxel[1] + half_size + 1)
            z_min = max(0, center_voxel[2] - half_size)
            z_max = min(resolution, center_voxel[2] + half_size + 1)
            
            masks[i, x_min:x_max, y_min:y_max, z_min:z_max] = True
        
        return masks


    def set_fixed_source_points(self, final_unguided_x0: torch.Tensor, decoder, target_points: np.ndarray, 
                                mode='voxel') -> None:
        """Set fixed source points from the final unguided x_0 prediction.
        
        Args:
            final_unguided_x0: final x_0 from complete unguided denoising [B, C, H, W, D]
            decoder: decoder function to convert latent to voxel occupancy  
            target_points: target points in world coordinates [N, 3] or [3]
        """
        # Decode final unguided x_0 to get occupancy
        ss_final = decoder(final_unguided_x0)
        target_voxels = _world_to_voxel(target_points, resolution=ss_final.shape[-1])
        if target_voxels.ndim == 1:
            target_voxels = target_voxels.reshape(1, -1)
        
        batch_size = ss_final.shape[0]
        all_occupied_coords = _find_occupied_voxels(ss_final)
        
        # Store fixed drag info for each batch
        self.fixed_drag_info = []
        
        for b in range(batch_size):
            occupied_coords = all_occupied_coords[b]
            batch_drag_info = self._compute_fixed_drag_info(
                ss_final, target_voxels, b, occupied_coords, mode=mode
            )

            # Phase1: explicit anchors (nearest occupied voxels themselves)
            nearest_voxels, nearest_dists = self.find_nearest_occupied_voxels_vectorized(
                target_voxels, occupied_coords
            )
            batch_drag_info["source_anchor_voxels"] = nearest_voxels.astype(np.int32)  # [N,3]
            batch_drag_info["source_anchor_dists"] = nearest_dists.astype(np.float32)  # [N]

            self.fixed_drag_info.append(batch_drag_info)
    
    def _find_common_neighborhood(self, target_points, source_points, resolution):

        # Step 3: Calculate neighborhoods in feature space with consistent sizing
        target_masks_feat = []
        source_masks_feat = []
        
        for i in range(len(target_points)):
            target_center = target_points[i]
            source_center = source_points[i]
            half_size = self.neighborhood_size // 2
            
            # Calculate relative bounds for target (how much we can extend from center)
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
            
            # Take intersection of relative bounds (most restrictive)
            common_x_min_rel = max(target_x_min_rel, source_x_min_rel)
            common_x_max_rel = min(target_x_max_rel, source_x_max_rel)
            common_y_min_rel = max(target_y_min_rel, source_y_min_rel)
            common_y_max_rel = min(target_y_max_rel, source_y_max_rel)
            common_z_min_rel = max(target_z_min_rel, source_z_min_rel)
            common_z_max_rel = min(target_z_max_rel, source_z_max_rel)
            
            # Convert back to absolute coordinates for each center
            target_mask = torch.zeros((resolution, resolution, resolution), dtype=torch.bool)
            source_mask = torch.zeros((resolution, resolution, resolution), dtype=torch.bool)
            
            if (common_x_max_rel > common_x_min_rel and 
                common_y_max_rel > common_y_min_rel and 
                common_z_max_rel > common_z_min_rel):
                
                target_mask[target_center[0] + common_x_min_rel:target_center[0] + common_x_max_rel,
                           target_center[1] + common_y_min_rel:target_center[1] + common_y_max_rel,
                           target_center[2] + common_z_min_rel:target_center[2] + common_z_max_rel] = True
                
                source_mask[source_center[0] + common_x_min_rel:source_center[0] + common_x_max_rel,
                           source_center[1] + common_y_min_rel:source_center[1] + common_y_max_rel,
                           source_center[2] + common_z_min_rel:source_center[2] + common_z_max_rel] = True
            
            target_masks_feat.append(target_mask)
            source_masks_feat.append(source_mask)
        
        target_masks_feat = torch.stack(target_masks_feat)
        source_masks_feat = torch.stack(source_masks_feat)

        return target_masks_feat, source_masks_feat

    def _compute_fixed_drag_info(self, ss: torch.Tensor, target_voxels: np.ndarray, 
                                batch_idx: int, occupied_coords: np.ndarray,
                                mode: str) -> Dict[str, Any]:
        """Compute fixed drag info with only essential coordinates needed for loss and visualization."""
        assert mode in ['feature', 'voxel'], "Mode must be 'feature' or 'voxel'"
        if len(occupied_coords) == 0:
            return {
                'edit_voxels_coord': [],
                'content_voxels_coord': [],
                'edit_features_coord': [],
                'content_features_coord': []
            }
        
        voxel_resolution = ss.shape[-1]  # 64
        feature_resolution = 16  # Feature space resolution
        
        # Step 1: Find nearest occupied points in voxel space (64³)
        nearest_voxels, distances = self.find_nearest_occupied_voxels_vectorized(target_voxels, occupied_coords)
        
        # Step 2: Convert source/target points to feature space (16³)
        scale_factor = feature_resolution / voxel_resolution  # 16/64 = 0.25
        target_voxels_feat = np.clip((target_voxels * scale_factor).astype(int), 0, feature_resolution - 1)
        source_voxels_feat = np.clip((nearest_voxels * scale_factor).astype(int), 0, feature_resolution - 1)
        
        if mode == 'voxel':
            target_masks_voxel, source_masks_voxel = self._find_common_neighborhood(
                target_voxels, nearest_voxels, voxel_resolution)
        elif mode == 'feature':
            # Step 3: Calculate neighborhoods in feature space with consistent sizing
            target_masks_feat, source_masks_feat = self._find_common_neighborhood(
                target_voxels_feat, source_voxels_feat, feature_resolution
            )

            # Step 4: Convert neighborhoods back to voxel space for visualization
            target_masks_voxel = F.interpolate(
                target_masks_feat.float().unsqueeze(1), 
                size=(voxel_resolution, voxel_resolution, voxel_resolution), 
                mode='nearest'
            ).squeeze(1).bool()
            
            source_masks_voxel = F.interpolate(
                source_masks_feat.float().unsqueeze(1), 
                size=(voxel_resolution, voxel_resolution, voxel_resolution), 
                mode='nearest'
            ).squeeze(1).bool()
        
        # Create union of all edit masks at once for content calculation
        all_edit_mask_voxel = (target_masks_voxel | source_masks_voxel).any(dim=0)  # [H, W, D]
        # Content area is complement of union of all edit areas
        content_mask_voxel = ~all_edit_mask_voxel
        # Extract edit coordinates (per target-source pair) and content coordinates (shared) 
        edit_target_voxels_coord = []    # [num_pairs][neighborhood_coords] - target neighborhoods (voxel space)
        edit_source_voxels_coord = []    # [num_pairs][neighborhood_coords] - source neighborhoods (voxel space)
        
        if mode == 'feature':
            all_edit_mask_feat = (target_masks_feat | source_masks_feat).any(dim=0)  # [H, W, D]
            content_mask_feat = ~all_edit_mask_feat
            edit_target_features_coord = []  # [num_pairs][neighborhood_coords] - target neighborhoods
            edit_source_features_coord = []  # [num_pairs][neighborhood_coords] - source neighborhoods 

        # Extract coordinates for each target-source pair
        for i in range(len(target_voxels)):
            target_coords_voxel = torch.nonzero(target_masks_voxel[i], as_tuple=False).numpy()
            source_coords_voxel = torch.nonzero(source_masks_voxel[i], as_tuple=False).numpy()
            # Store edit coordinates separately for each pair
            edit_target_voxels_coord.append(target_coords_voxel.tolist())
            edit_source_voxels_coord.append(source_coords_voxel.tolist())
        
            if mode == 'feature':
                target_coords_feat = torch.nonzero(target_masks_feat[i], as_tuple=False).numpy()
                source_coords_feat = torch.nonzero(source_masks_feat[i], as_tuple=False).numpy()
                edit_target_features_coord.append(target_coords_feat.tolist())
                edit_source_features_coord.append(source_coords_feat.tolist())

        # Extract content coordinates
        content_voxels_coord = torch.nonzero(content_mask_voxel, as_tuple=False).numpy().tolist()
        
        distance_map_voxel_to_target, distance_map_voxel_to_source = \
            self._calculate_distance_map(target_voxels, nearest_voxels, voxel_resolution, device=ss.device)
        distance_map_voxel_to_target = (distance_map_voxel_to_target / 0.6).clamp_max(1.0)
        distance_map_voxel_to_source = (distance_map_voxel_to_source / 0.6).clamp_max(1.0)

        if mode == 'feature':
            content_features_coord = torch.nonzero(content_mask_feat, as_tuple=False).numpy().tolist()
            # Calculate distance matrices - min distance to any source or target
            distance_map_feat_to_target, distance_map_feat_to_source = \
                self._calculate_distance_map(target_voxels_feat, source_voxels_feat, feature_resolution, device=ss.device)
            distance_map_feat_to_target = (distance_map_feat_to_target / 0.6).clamp_max(1.0)
            distance_map_feat_to_source = (distance_map_feat_to_source / 0.6).clamp_max(1.0)

        # Calculate non-overlapping source coordinates for occupancy penalty
        if self.penalty_shrink_only:
            # Only include source coordinates from pairs where source is farther from center than target (shrink operation)
            voxel_center = np.array([voxel_resolution / 2, voxel_resolution / 2, voxel_resolution / 2])
            
            shrink_source_coords = []
            shrink_target_coords = []
            
            # For each target-source pair, check if it represents a shrink operation
            for i, (target_coords, source_coords) in enumerate(zip(edit_target_voxels_coord, edit_source_voxels_coord)):
                if target_coords and source_coords and i < len(target_voxels) and i < len(nearest_voxels):
                    # Calculate distances from center for the reference points
                    target_center_dist = np.linalg.norm(target_voxels[i] - voxel_center)
                    source_center_dist = np.linalg.norm(nearest_voxels[i] - voxel_center)
                    
                    # Only include if source is farther from center (shrink operation)
                    if source_center_dist > target_center_dist:
                        shrink_source_coords.extend(source_coords)
                        shrink_target_coords.extend(target_coords)
            
            all_source_coords = shrink_source_coords
            all_target_coords = shrink_target_coords
        else:
            # Original behavior: include all source and target coordinates
            all_source_coords = []
            for source_coords in edit_source_voxels_coord:
                if source_coords:
                    all_source_coords.extend(source_coords)
            
            all_target_coords = []
            for target_coords in edit_target_voxels_coord:
                if target_coords:
                    all_target_coords.extend(target_coords)
        
        non_overlapping_source_coords = []
        if all_source_coords:
            # Create sets for efficient overlap detection
            source_set = set(tuple(coord) for coord in all_source_coords)
            target_set = set(tuple(coord) for coord in all_target_coords)
            
            # Find source coordinates that don't overlap with any target
            non_overlapping_source = source_set - target_set
            non_overlapping_source_coords = list(non_overlapping_source)

        return_dict = {
            'edit_target_voxels_coord': edit_target_voxels_coord,      # [num_pairs][neighborhood_coords]
            'edit_source_voxels_coord': edit_source_voxels_coord,      # [num_pairs][neighborhood_coords]
            'content_voxels_coord': content_voxels_coord,              # [coords] - shared content area
            'non_overlapping_source_voxels_coord': non_overlapping_source_coords,  # [coords] - source coords excluding target overlaps
            'd_to_target_map_voxels': distance_map_voxel_to_target,             # [H, W, D] - normalized distance map
            'd_to_source_map_voxels': distance_map_voxel_to_source,             # [H, W, D] - normalized distance map
            'target_voxels': target_voxels
        }
        if mode == 'feature':
            return_dict.update({
                'edit_target_features_coord': edit_target_features_coord,  # [num_pairs][neighborhood_coords]
                'edit_source_features_coord': edit_source_features_coord,  # [num_pairs][neighborhood_coords]
                'content_features_coord': content_features_coord,          # [coords] - shared content area
                'd_to_target_map_features': distance_map_feat_to_target,            # [H, W, D] - normalized distance map
                'd_to_source_map_features': distance_map_feat_to_source,            # [H, W, D] - normalized distance map
            })

        return return_dict
    
    def _calculate_distance_map(self, target_points: np.ndarray, source_points: np.ndarray,
                               resolution: int, device='cpu') -> torch.Tensor:
        """Calculate normalized distance map showing min distance to any target or source point.
        
        Args:
            target_points: Array of target point coordinates [N, 3]
            source_points: Array of source point coordinates [N, 3] 
            resolution: Grid resolution for the distance map
            
        Returns:
            distance_map: [H, W, D] tensor with normalized distances (0 to 1)
        """
        # Create coordinate grids
        coords = torch.meshgrid(
            torch.arange(resolution, dtype=torch.float32, device=device),
            torch.arange(resolution, dtype=torch.float32, device=device),
            torch.arange(resolution, dtype=torch.float32, device=device),
            indexing='ij',
        )
        grid_coords = torch.stack(coords, dim=-1)  # [H, W, D, 3]
        
        # # Combine all points (targets and sources)
        # all_points = np.concatenate([target_points, source_points], axis=0)  # [2N, 3]
        # all_points_tensor = torch.from_numpy(all_points.astype(np.float32))  # [2N, 3]

        target_point_tensor = torch.from_numpy(target_points.astype(np.float32)).to(device)  # [N, 3]
        source_point_tensor = torch.from_numpy(source_points.astype(np.float32)).to(device)  # [N, 3]

        # if len(all_points) == 0:
        #     # If no points, return maximum distance everywhere
        #     return torch.ones((resolution, resolution, resolution))
        
        # Calculate minimum distance to any point for each voxel
        # grid_coords: [H, W, D, 3], all_points_tensor: [2N, 3]
        # We need to compute distance from each grid point to each reference point
        grid_flat = grid_coords.view(-1, 3)  # [H*W*D, 3]
        
        # Compute all pairwise distances
        distances = torch.cdist(grid_flat, target_point_tensor)  # [H*W*D, 2N]
        
        # Take minimum distance to any reference point
        min_distances = distances.min(dim=1)[0]  # [H*W*D]
        
        # Reshape back to 3D
        distance_map = min_distances.view(resolution, resolution, resolution)
        
        distance_map_to_target = distance_map / resolution  # Normalize to [0, 1]

        # Compute all pairwise distances
        distances = torch.cdist(grid_flat, source_point_tensor)  # [H*W*D, 2N]
        
        # Take minimum distance to any reference point
        min_distances = distances.min(dim=1)[0]  # [H*W*D]
        
        # Reshape back to 3D
        distance_map = min_distances.view(resolution, resolution, resolution)
        
        distance_map_to_source = distance_map / resolution  # Normalize to [0, 1]


        return distance_map_to_target, distance_map_to_source

    def apply_guidance(self, pred_x, ref_x, guidance_strength,
                    pred_x_interm: Optional[torch.Tensor] = None,
                    ref_x_interm: Optional[torch.Tensor] = None, 
                    decoder: Optional[Any] = None,
                    mode: str = 'feature',
                    calc_grad: bool = True,
                    enable_grad: bool = True,
                    **kwargs) -> tuple:
        """Apply drag-based guidance with feature supervision and parallelization."""

        # Enable gradient computation
        if not pred_x.requires_grad:
            guided_x = pred_x.clone().requires_grad_(enable_grad)
        else:
            guided_x = pred_x

        if calc_grad:
            assert enable_grad, "enable_grad must be True if calc_grad is True"

        assert mode in ['feature', 'voxel']
        if mode == 'feature':
            guided_x_prev = guided_x
            ref_x_prev = ref_x
        elif mode == 'voxel':
            guided_x_0 = guided_x
            ref_ss = ref_x
        
        with torch.set_grad_enabled(enable_grad):
            total_loss = 0.0
            total_edit_loss = 0.0
            total_content_loss = 0.0
            total_source_penalty_loss = 0.0
            
            if mode == 'voxel':
                print(f"Using decoder to get voxel map", decoder)
                ss = decoder(guided_x_0)

            batch_size = guided_x.shape[0]
            # Extract features from reference and guided x_t
            for b in range(batch_size):
                drag_guidance_info = self.fixed_drag_info[b]
                
                batch_edit_loss = 0.0
                batch_content_loss = 0.0
                batch_source_penalty_loss = 0.0
                if not self.use_feature_supervision:
                    if mode == 'feature':
                        # Align reference features in feature mode using decoder/encoder if available
                        assert decoder is not None, "decoder is required for feature mode"
                        ref_x_align = self._build_ref_x_align_feature(
                            guided_x_prev[b:b+1], ref_x_prev[b:b+1], decoder, drag_guidance_info
                        )
                        # Vectorized edit and content loss computation
                        edit_loss, content_loss = self._compute_vectorized_losses(
                            guided_x_prev[b:b+1], ref_x_align, drag_guidance_info,
                            mode=mode
                        )
                    elif mode == 'voxel':
                        edit_loss, content_loss = self._compute_vectorized_losses(
                            ss[b:b+1], ref_ss[b:b+1], drag_guidance_info,
                            mode=mode
                        )
                        # Add source occupancy penalty for voxel mode
                        if self.source_occupancy_penalty_weight > 0:
                            batch_source_penalty_loss = self._compute_source_occupancy_penalty(
                                ss[b:b+1], drag_guidance_info
                            )
                    batch_edit_loss += edit_loss
                    batch_content_loss += content_loss
                else:
                    assert pred_x_interm is not None
                    assert ref_x_interm is not None

                    # Apply feature supervision for each DiT layer with parallelization
                    for layer_idx, (ref_feat, guided_feat) in enumerate(zip(ref_x_interm, pred_x_interm)):
                        
                        # Vectorized edit and content loss computation
                        edit_loss, content_loss = self._compute_vectorized_losses(
                            guided_feat[b:b+1], ref_feat[b:b+1], drag_guidance_info
                        )
                        batch_edit_loss += edit_loss
                        batch_content_loss += content_loss
                    
                batch_loss = self.feature_weight * batch_edit_loss + \
                    self.content_preservation_weight * batch_content_loss + \
                    self.source_occupancy_penalty_weight * batch_source_penalty_loss
                
                total_edit_loss += batch_edit_loss
                total_content_loss += batch_content_loss
                total_source_penalty_loss += batch_source_penalty_loss
                total_loss += batch_loss
            
            total_loss = total_loss / max(batch_size, 1)
            total_edit_loss = total_edit_loss / max(batch_size, 1)
            total_content_loss = total_content_loss / max(batch_size, 1)
            total_source_penalty_loss = total_source_penalty_loss / max(batch_size, 1)

        if calc_grad:
            # Compute gradient and apply guidance
            # if isinstance(total_loss, torch.Tensor) and total_loss.requires_grad:
            grad = torch.autograd.grad(total_loss, guided_x, retain_graph=False)[0]
            guided_x_updated = guided_x - guidance_strength * grad
            # else:
            #     guided_x_prev_updated = guided_x_prev
        else:
            guided_x_updated = guided_x.detach()

        print(f"Drag {total_loss=:.4f}, {total_edit_loss=:.4f}, {total_content_loss=:.4f}, {total_source_penalty_loss=:.4f}")

        if not enable_grad:
            total_loss = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
        total_edit_loss = total_edit_loss.item() if isinstance(total_edit_loss, torch.Tensor) else total_edit_loss
        total_content_loss = total_content_loss.item() if isinstance(total_content_loss, torch.Tensor) else total_content_loss
        total_source_penalty_loss = total_source_penalty_loss.item() if isinstance(total_source_penalty_loss, torch.Tensor) else total_source_penalty_loss
        loss_dict = {
            "loss_drag": total_loss,
            "loss_edit": total_edit_loss,
            "loss_content": total_content_loss,
            "loss_source_penalty": total_source_penalty_loss,
            "main_loss_name": "loss_drag",
        }

        if mode == 'voxel':
            total_distance_mean, nearest_distances, nearest_voxels = \
                self._compute_nearest_dist_error(ss, self.fixed_drag_info)
            total_occupancy_loss, occupancy_losses, ray_coords_list = \
                self._compute_contact_occupancy_error(ss, self.fixed_drag_info)
            error_dict = {
                'error_nn_distance': total_distance_mean,
                'error_occupancy': total_occupancy_loss,
                'error_contact': total_distance_mean + total_occupancy_loss,
            }
            #print error dict with :4f
            print("error_dict:", {k: f"{v:.4f}" for k, v in error_dict.items()})
            return guided_x_updated.detach(), loss_dict, error_dict
        return guided_x_updated.detach(), loss_dict, dict()

    def _compute_nearest_dist_error(self, ss, drag_guidance_info):
        """The contact error is a weighted sum between the distance fom the target voxel to 
        the nearest occupied voxel and the occupancy of voxels along the direction shooting 
        from the center to the target voxel, starting from the target voxel to the boundary."""
        
        # Get dimensions
        batch_size = ss.shape[0]
        target_voxels = drag_guidance_info[0].get('target_voxels', None)
        
        if target_voxels is None or len(target_voxels) == 0:
            return 0.0
            
        n = target_voxels.shape[0]  # number of target voxels
        
        # Initialize output arrays
        nearest_voxels = torch.zeros((batch_size, n, 3), device=ss.device, dtype=torch.long)
        nearest_distances = torch.zeros((batch_size, n), device=ss.device, dtype=torch.float32)
        
        total_distance_mean = 0.0
        
        for b in range(batch_size):
            # Get occupancy mask for this batch
            occ_mask = ss[b, 0] > 0  # shape: (m, m, m)
            
            # Find all occupied voxel coordinates
            occupied_coords = torch.nonzero(occ_mask, as_tuple=False)  # shape: (num_occupied, 3)
            
            if occupied_coords.shape[0] == 0:
                # No occupied voxels, set distances to maximum
                nearest_distances[b] = float('inf')
                nearest_voxels[b] = torch.zeros((n, 3), device=ss.device, dtype=torch.long)
                continue
            
            # Convert target_voxels to tensor
            target_tensor = torch.tensor(target_voxels, device=ss.device, dtype=torch.float32)  # (n, 3)
            occupied_tensor = occupied_coords.float()  # (num_occupied, 3)
            
            # Compute distances from each target voxel to all occupied voxels
            # target_tensor: (n, 3), occupied_tensor: (num_occupied, 3)
            distances = torch.cdist(target_tensor, occupied_tensor, p=2)  # (n, num_occupied)
            
            # Find nearest occupied voxel for each target voxel
            min_distances, min_indices = torch.min(distances, dim=1)  # (n,), (n,)
            
            # Store results
            nearest_distances[b] = min_distances
            nearest_voxels[b] = occupied_coords[min_indices]  # (n, 3)
            
            # Add to total distance sum
            total_distance_mean += min_distances.mean().item()

        return total_distance_mean, nearest_distances, nearest_voxels

    def _compute_contact_occupancy_error(self, ss, drag_guidance_info):
        """Compute contact occupancy error that penalizes occupancy on the outer side of target voxels.
        
        The error is defined as the sum of the occupancy of voxels along the direction shooting 
        from the center to the target voxel, starting from the target voxel to the boundary.
        
        Args:
            ss: Dense voxel map of shape b*1*m*m*m
            drag_guidance_info: Dictionary containing target_voxels
            
        Returns:
            occupancy_losses: b*n tensor of occupancy losses for each target voxel
            ray_coords_list: b*n list where each element contains coordinates of voxels 
                           on the ray with positive occupancy
        """
        # Get dimensions
        batch_size = ss.shape[0]
        resolution = ss.shape[-1]  # m
        target_voxels = drag_guidance_info[0].get('target_voxels', None)
        
        if target_voxels is None or len(target_voxels) == 0:
            return torch.zeros((batch_size, 0), device=ss.device), []
            
        n = target_voxels.shape[0]  # number of target voxels
        
        # Initialize output
        occupancy_losses = torch.zeros((batch_size, n), device=ss.device)
        ray_coords_list = [[[] for _ in range(n)] for _ in range(batch_size)]
        
        for b in range(batch_size):
            # Apply 2*sigmoid - 1 so only positive values indicate occupancy
            occupancy = 2 * torch.sigmoid(ss[b, 0]) - 1  # shape: (m, m, m), range [-1, 1]
            
            # Find center of mass of occupied voxels as the "center"
            center = torch.tensor([resolution/2, resolution/2, resolution/2], 
                                device=ss.device, dtype=torch.float32)
            
            for i, target_voxel in enumerate(target_voxels):
                target_pos = torch.tensor(target_voxel, device=ss.device, dtype=torch.float32)
                
                # Calculate ray direction from center to target voxel
                ray_direction = target_pos - center
                ray_length = torch.norm(ray_direction)
                
                if ray_length < 1e-6:
                    # Target is at center, skip
                    continue
                    
                ray_direction = ray_direction / ray_length  # normalize
                
                # Cast ray from target voxel outward to boundary
                # Start from target voxel position
                current_pos = target_pos.clone()
                step_size = 0.5  # Sub-voxel stepping for better sampling
                total_occupancy = 0.0
                ray_coords = []
                visited_voxels = set()  # Track visited voxels to avoid double counting
                
                # Continue until we hit the boundary
                max_steps = int(resolution * 2)  # Safety limit
                for step in range(max_steps):
                    # Move along ray
                    current_pos = current_pos + step_size * ray_direction
                    
                    # Check if we're still within bounds
                    if (current_pos < 0).any() or (current_pos >= resolution).any():
                        break
                    
                    # Get voxel coordinates (round to nearest integer)
                    voxel_coords = torch.round(current_pos).long()
                    
                    # Clamp to valid range
                    voxel_coords = torch.clamp(voxel_coords, 0, resolution - 1)
                    
                    # Create coordinate tuple for tracking
                    coord_tuple = (voxel_coords[0].item(), voxel_coords[1].item(), voxel_coords[2].item())
                    
                    # Skip if we've already processed this voxel
                    if coord_tuple in visited_voxels:
                        continue
                    
                    visited_voxels.add(coord_tuple)
                    
                    # Get occupancy at this voxel
                    voxel_occupancy = occupancy[voxel_coords[0], voxel_coords[1], voxel_coords[2]]
                    
                    # Only consider positive occupancy (occupied voxels)
                    if voxel_occupancy > 0:
                        # Add to total occupancy loss
                        total_occupancy += voxel_occupancy
                        # Record this coordinate
                        ray_coords.append(list(coord_tuple))
                
                occupancy_losses[b, i] = total_occupancy
                ray_coords_list[b][i] = ray_coords

        total_occupancy_loss = occupancy_losses.mean().item()
        return total_occupancy_loss, occupancy_losses, ray_coords_list

    def _compute_vectorized_losses(self, guided_feat: torch.Tensor, ref_feat: torch.Tensor,
                                  drag_guidance_info: Dict, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute edit and content losses using coordinate-based approach with proper pairing."""
        assert mode in ['feature', 'voxel']
        if mode == 'feature':
            edit_target_coords = drag_guidance_info.get('edit_target_features_coord', [])
            edit_source_coords = drag_guidance_info.get('edit_source_features_coord', [])
            content_coords = drag_guidance_info.get('content_features_coord', [])
            d_to_target_map = drag_guidance_info.get('d_to_target_map_features', None)
            d_to_source_map = drag_guidance_info.get('d_to_source_map_features', None)
        elif mode == 'voxel':
            edit_target_coords = drag_guidance_info.get('edit_target_voxels_coord', [])
            edit_source_coords = drag_guidance_info.get('edit_source_voxels_coord', [])
            content_coords = drag_guidance_info.get('content_voxels_coord', [])
            d_to_target_map = drag_guidance_info.get('d_to_target_map_voxels', None)
            d_to_source_map = drag_guidance_info.get('d_to_source_map_voxels', None)

        if not edit_target_coords and not edit_source_coords and not content_coords:
            print("Warning: no edit or content coordinates available for loss computation.")
            return torch.tensor(0.0, device=guided_feat.device), torch.tensor(0.0, device=guided_feat.device)
        
        # Compute edit loss per target-source pair
        edit_loss = torch.tensor(0.0, device=guided_feat.device)
        num_pairs = len(edit_target_coords)
        
        dweight_edit_list = []
        if num_pairs > 0 and self.feature_weight > 0:
            total_pair_loss = 0.0
            valid_pairs = 0
            
            for i in range(num_pairs):
                target_coords = edit_target_coords[i]
                source_coords = edit_source_coords[i] 
                
                if target_coords and source_coords:
                    # Convert to tensors
                    target_indices = torch.tensor(target_coords, device=guided_feat.device)  # [N_target, 3]
                    source_indices = torch.tensor(source_coords, device=guided_feat.device)   # [N_source, 3]
                    
                    if target_indices.shape[0] > 0 and source_indices.shape[0] > 0:
                        # Extract features for this pair
                        guided_target = guided_feat[0, :, target_indices[:, 0], target_indices[:, 1], target_indices[:, 2]]  # [C, N_target]
                        ref_source = ref_feat[0, :, source_indices[:, 0], source_indices[:, 1], source_indices[:, 2]].detach()  # [C, N_source]
                        d_to_target = d_to_target_map[target_indices[:, 0], target_indices[:, 1], target_indices[:, 2]]  # [N_target]
                        d_to_source = d_to_source_map[source_indices[:, 0], source_indices[:, 1], source_indices[:, 2]]  # [N_source]

                        # Local loss: point-wise similarity (if same number of points)
                        if guided_target.shape[1] == ref_source.shape[1]:
                            if mode == 'feature':
                                dweight_edit = (1-d_to_target) * (1-d_to_source)
                                cos_sim_local = F.cosine_similarity(guided_target, ref_source, dim=0) * dweight_edit  # [N]
                                local_loss = (1.0 / (0.5 * cos_sim_local + 0.5)).mean()
                            elif mode == 'voxel':
                                # Implement voxel-based local loss based on l2
                                sign_flipped_flag = (guided_target.sign() * ref_source.sign()) < 0
                                dweight_edit = sign_flipped_flag * (1-d_to_target) * (1-d_to_source)
                                if self.loss_as_mean:
                                    l2_dist = (guided_target - ref_source).pow(2) * dweight_edit * 0.1
                                    local_loss = l2_dist.sum(dim=0).mean()
                                else:
                                    l2_dist = (guided_target - ref_source).pow(2) * dweight_edit * 0.00001
                                    local_loss = l2_dist.sum(dim=0).sum()
                            dweight_edit_list.append(dweight_edit.squeeze(0))
                        else:
                            raise ValueError("Target and source neighborhoods must have the same number of points for local loss.")
                        
                        if mode == 'feature':
                            # Global loss: mean feature similarity
                            guided_target_mean = (guided_target * (1-d_to_target)).mean(dim=1)  # [C]
                            ref_source_mean = (ref_source * (1-d_to_source)).mean(dim=1)        # [C]
                            cos_sim_global = F.cosine_similarity(guided_target_mean, ref_source_mean, dim=0)  # scalar
                            global_loss = 1.0 / (0.5 * cos_sim_global + 0.5)
                            
                            pair_loss = local_loss + global_loss
                        elif mode == 'voxel':
                            pair_loss = local_loss
                        total_pair_loss += pair_loss
                        valid_pairs += 1
            
            if valid_pairs > 0:
                edit_loss = total_pair_loss / valid_pairs

            drag_guidance_info['dweight_edit'] = dweight_edit_list
        
        # Compute content preservation loss using shared content area
        content_loss = torch.tensor(0.0, device=guided_feat.device)
        if content_coords and self.content_preservation_weight > 0:
            content_indices = torch.tensor(content_coords, device=guided_feat.device)  # [N, 3]
            if content_indices.shape[0] > 0:
                # Extract features at content locations
                guided_content = guided_feat[0, :, content_indices[:, 0], content_indices[:, 1], content_indices[:, 2]]  # [C, N]
                ref_content = ref_feat[0, :, content_indices[:, 0], content_indices[:, 1], content_indices[:, 2]].detach()  # [C, N]
                d_to_target = d_to_target_map[content_indices[:, 0], content_indices[:, 1], content_indices[:, 2]]  # [N]
                d_to_source = d_to_source_map[content_indices[:, 0], content_indices[:, 1], content_indices[:, 2]]  # [N]
                if mode == 'feature':
                    # Apply MVDrag3D loss formulation for content preservation
                    dweight_content = d_to_target * d_to_source
                    cos_sim = F.cosine_similarity(guided_content, ref_content, dim=0) * dweight_content  # [N]
                    content_loss = (1.0 / (0.5 * cos_sim + 0.5)).mean()
                elif mode == 'voxel':
                    sign_flipped_flag = (guided_content.sign() * ref_content.sign()) < 0
                    dweight_content = sign_flipped_flag * d_to_target * d_to_source
                    if self.loss_as_mean:
                        l2_dist = (guided_content - ref_content).pow(2) * dweight_content * 0.1
                        content_loss = l2_dist.sum(dim=0).mean()
                    else:
                        l2_dist = (guided_content - ref_content).pow(2) * dweight_content * 0.00001
                        content_loss = l2_dist.sum(dim=0).sum()
                drag_guidance_info['dweight_content'] = dweight_content.squeeze(0)

        return edit_loss, content_loss
    
    def _compute_source_occupancy_penalty(self, guided_voxels: torch.Tensor,
                                          drag_guidance_info: Dict) -> torch.Tensor:
        """Compute source occupancy penalty that penalizes occupancy in source neighborhoods,
        excluding overlapping areas with target neighborhoods. Only works for voxel mode.
        
        Args:
            guided_voxels: Guided voxel occupancy [1, 1, H, W, D]
            drag_guidance_info: Dictionary containing precomputed non-overlapping source coordinates
            
        Returns:
            source_penalty_loss: Scalar tensor representing the penalty loss
        """
        non_overlapping_source_coords = drag_guidance_info.get('non_overlapping_source_voxels_coord', [])

        if not non_overlapping_source_coords:
            return torch.tensor(0.0, device=guided_voxels.device)
        
        # Convert to tensor
        non_overlap_coords = torch.tensor(non_overlapping_source_coords, 
                                        device=guided_voxels.device, dtype=torch.long)
        
        # Extract occupancy values for non-overlapping source region
        source_occupancy = guided_voxels[0, 0, non_overlap_coords[:, 0], 
                                       non_overlap_coords[:, 1], non_overlap_coords[:, 2]]
        
        # Find positive (occupied) voxels and penalize them
        positive_occupancy = torch.clamp(source_occupancy, min=-1)
        if self.loss_as_mean:
            source_penalty_loss = ((positive_occupancy+1).pow(2) * 0.1).mean()
        else:
            source_penalty_loss = ((positive_occupancy+1).pow(2)*0.00001).sum()
        
        return source_penalty_loss
    
    def _create_visualization_dict(self, decoder, guided_x_0: torch.Tensor,
                                   ref_x_0: torch.Tensor,
                                   target_point: Optional[np.ndarray] = None) -> Dict:
        """Create visualization dictionary matching VoxelGuidanceBase format."""
        with torch.no_grad():
            ss_guided = decoder(guided_x_0)
            ss_ref = decoder(ref_x_0)
            if torch.isnan(ss_guided).any():
                print("Warning: NaN values in decoded occupancy grid. Visualization may not be accurate.")
            resolution = ss_guided.shape[-1]

            # Find all occupied voxels after guidance
            occupied_coords_list_guided = _find_occupied_voxels(ss_guided)
            occupied_coords_list_ref = _find_occupied_voxels(ss_ref)
            # print(f"{occupied_coords_list_ref[0].shape=}")
            # print(f"{occupied_coords_list_guided[0].shape=}")

            # Generate same items as VoxelGuidanceBase when guidance_info_list is None
            prefix = 'pred'
            voxels_dict = {
                f'occupied_{prefix}_voxels_world': [],
                f'occupied_{prefix}_voxels_occ': [],
                f'slice_{prefix}_voxels_z0': [],
            }
            guidance_info_list = self.fixed_drag_info
            if guidance_info_list is not None:
                # Generate items matching VoxelGuidanceBase guided format plus drag-specific items
                prefix = 'guided'
                voxels_dict_guided = {
                    'target_point': target_point,
                    f'occupied_{prefix}_voxels_world': [],
                    f'occupied_{prefix}_voxels_occ': [],
                    f'slice_{prefix}_voxels_z0': [],
                    # Drag-specific items
                    'edit_target_voxels_world': [],
                    'edit_target_voxels_occ': [],
                    'edit_target_voxels_guide': [],
                    'edit_target_voxels_dweight': [],
                    'edit_source_voxels_world': [],
                    'edit_source_voxels_occ': [],
                    'edit_source_voxels_guide': [],
                    'edit_source_voxels_dweight': [],
                    'content_target_voxels_world': [],
                    'content_target_voxels_occ': [],
                    'content_target_voxels_guide': [],
                    'content_target_voxels_dweight': [],
                    'content_source_voxels_world': [],
                    'content_source_voxels_occ': [],
                    'content_source_voxels_guide': [],
                    'content_source_voxels_dweight': [],
                    'occ_penalty_voxels_world': [],
                    'occ_penalty_voxels_occ': [],
                }
                voxels_dict.update(voxels_dict_guided)

            # Add drag-specific visualization (voxel or latent feature space)
            for b, (guidance_info, occupied_coords_guided, occupied_coords_ref) in enumerate(
                zip(guidance_info_list, occupied_coords_list_guided, occupied_coords_list_ref)):
                # Get edit coordinates (flatten all target and source neighborhoods)

                # Add distance maps to visualization
                d_to_target_map_voxels = guidance_info.get('d_to_target_map_voxels')
                d_to_source_map_voxels = guidance_info.get('d_to_source_map_voxels')

                dweight_edit = guidance_info.get('dweight_edit', None)
                dweight_content = guidance_info.get('dweight_content', None)
                if dweight_edit is None:
                    print('Warning: dweight_edit is None, probably because w_pos=0 and the guidance was not calculated. ')
                    # raise ValueError
                if dweight_content is None:
                    print('Warning: dweight_content is None, probably because w_neg=0 and the guidance was not calculated. ')
                    # raise ValueError

                # Detect feature-space visualization (16^3)
                use_feature_vis = guidance_info.get('edit_target_features_coord', None) is not None

                if use_feature_vis:
                    # -------- feature-space (16^3) visualization --------
                    feature_res = 16
                    voxel_res = resolution  # typically 64
                    scale = voxel_res // feature_res  # 4

                    d_to_target_map_feat = guidance_info.get('d_to_target_map_features', None)
                    d_to_source_map_feat = guidance_info.get('d_to_source_map_features', None)

                    # 1) Edit target (feature)
                    edit_target_coords_feat = guidance_info.get('edit_target_features_coord', [])
                    coords_all = []
                    occ_all = []
                    guide_coords_all = []
                    dweight_all = []
                    for i, coords_t in enumerate(edit_target_coords_feat):
                        if len(coords_t) == 0:
                            continue
                        coords_np = np.array(coords_t)
                        world_coord = _voxel_to_world(coords_np, feature_res)
                        # occupancy from voxel grid via upscaling latent coords
                        coords_vox = np.clip((coords_np * scale).astype(int), 0, voxel_res - 1)
                        target_coords_tensor_vox = torch.tensor(coords_vox, device=ss_guided.device, dtype=torch.long)
                        target_coords_occ = ss_guided[b, 0, target_coords_tensor_vox[:, 0], target_coords_tensor_vox[:, 1], target_coords_tensor_vox[:, 2]]
                        # weights from latent distance map
                        if d_to_target_map_feat is not None:
                            dmap_t = torch.as_tensor(d_to_target_map_feat, device=ss_guided.device)
                            target_coords_tensor_feat = torch.tensor(coords_np, device=ss_guided.device, dtype=torch.long)
                            target_coords_dweight = 1 - dmap_t[target_coords_tensor_feat[:, 0], target_coords_tensor_feat[:, 1], target_coords_tensor_feat[:, 2]]
                        else:
                            target_coords_dweight = torch.ones(len(coords_t), device=ss_guided.device)
                        occ_mask = target_coords_occ > 0
                        guide_mask = target_coords_dweight > 0
                        coords_all.append(world_coord[occ_mask.cpu().numpy()])
                        occ_all.append(target_coords_occ[occ_mask].cpu().numpy())
                        guide_coords_all.append(world_coord[guide_mask.cpu().numpy()])
                        dweight_all.append(target_coords_dweight[guide_mask].cpu().numpy())
                    if len(coords_all) > 0:
                        voxels_dict['edit_target_voxels_world'].append(np.concatenate(coords_all, axis=0))
                        voxels_dict['edit_target_voxels_occ'].append(np.concatenate(occ_all, axis=0))
                        voxels_dict['edit_target_voxels_guide'].append(np.concatenate(guide_coords_all, axis=0))
                        voxels_dict['edit_target_voxels_dweight'].append(np.concatenate(dweight_all, axis=0))

                    # 2) Edit source (feature)
                    edit_source_coords_feat = guidance_info.get('edit_source_features_coord', [])
                    coords_all = []
                    occ_all = []
                    guide_coords_all = []
                    dweight_all = []
                    for i, coords_t in enumerate(edit_source_coords_feat):
                        if len(coords_t) == 0:
                            continue
                        coords_np = np.array(coords_t)
                        world_coord = _voxel_to_world(coords_np, feature_res)
                        coords_vox = np.clip((coords_np * scale).astype(int), 0, voxel_res - 1)
                        source_coords_tensor_vox = torch.tensor(coords_vox, device=ss_ref.device, dtype=torch.long)
                        source_coords_occ = ss_ref[b, 0, source_coords_tensor_vox[:, 0], source_coords_tensor_vox[:, 1], source_coords_tensor_vox[:, 2]]
                        if d_to_source_map_feat is not None:
                            dmap_s = torch.as_tensor(d_to_source_map_feat, device=ss_ref.device)
                            source_coords_tensor_feat = torch.tensor(coords_np, device=ss_ref.device, dtype=torch.long)
                            source_coords_dweight = 1 - dmap_s[source_coords_tensor_feat[:, 0], source_coords_tensor_feat[:, 1], source_coords_tensor_feat[:, 2]]
                        else:
                            source_coords_dweight = torch.ones(len(coords_t), device=ss_ref.device)
                        occ_mask = source_coords_occ > 0
                        guide_mask = source_coords_dweight > 0
                        coords_all.append(world_coord[occ_mask.cpu().numpy()])
                        occ_all.append(source_coords_occ[occ_mask].cpu().numpy())
                        guide_coords_all.append(world_coord[guide_mask.cpu().numpy()])
                        dweight_all.append(source_coords_dweight[guide_mask].cpu().numpy())
                    if len(coords_all) > 0:
                        voxels_dict['edit_source_voxels_world'].append(np.concatenate(coords_all, axis=0))
                        voxels_dict['edit_source_voxels_occ'].append(np.concatenate(occ_all, axis=0))
                        voxels_dict['edit_source_voxels_guide'].append(np.concatenate(guide_coords_all, axis=0))
                        voxels_dict['edit_source_voxels_dweight'].append(np.concatenate(dweight_all, axis=0))

                    # 3) Content (feature)
                    content_coords_feat = guidance_info.get('content_features_coord', [])
                    if len(content_coords_feat) > 0:
                        coords_np = np.array(content_coords_feat)
                        world_coord = _voxel_to_world(coords_np, feature_res)
                        coords_vox = np.clip((coords_np * scale).astype(int), 0, voxel_res - 1)
                        coord_tensor_vox = torch.tensor(coords_vox, device=ss_guided.device, dtype=torch.long)
                        coord_occ_g = ss_guided[b, 0, coord_tensor_vox[:, 0], coord_tensor_vox[:, 1], coord_tensor_vox[:, 2]]
                        coord_occ_r = ss_ref[b, 0, coord_tensor_vox[:, 0], coord_tensor_vox[:, 1], coord_tensor_vox[:, 2]]
                        if d_to_target_map_feat is not None:
                            dmap_t = torch.as_tensor(d_to_target_map_feat, device=ss_guided.device)
                            coord_tensor_feat = torch.tensor(coords_np, device=ss_guided.device, dtype=torch.long)
                            coord_dweight_t = dmap_t[coord_tensor_feat[:, 0], coord_tensor_feat[:, 1], coord_tensor_feat[:, 2]]
                        else:
                            coord_dweight_t = torch.ones(len(coords_np), device=ss_guided.device)
                        # target side
                        occ_mask = coord_occ_g > 0
                        voxels_dict['content_target_voxels_world'].append(world_coord[occ_mask.cpu().numpy()])
                        voxels_dict['content_target_voxels_occ'].append(coord_occ_g[occ_mask].cpu().numpy())
                        guide_mask = coord_dweight_t > 0
                        voxels_dict['content_target_voxels_guide'].append(world_coord[guide_mask.cpu().numpy()])
                        voxels_dict['content_target_voxels_dweight'].append(coord_dweight_t[guide_mask].cpu().numpy())
                        # source side
                        if d_to_source_map_feat is not None:
                            dmap_s = torch.as_tensor(d_to_source_map_feat, device=ss_ref.device)
                            coord_dweight_s = dmap_s[coord_tensor_feat[:, 0], coord_tensor_feat[:, 1], coord_tensor_feat[:, 2]]
                        else:
                            coord_dweight_s = torch.ones(len(coords_np), device=ss_ref.device)
                        occ_mask = coord_occ_r > 0
                        voxels_dict['content_source_voxels_world'].append(world_coord[occ_mask.cpu().numpy()])
                        voxels_dict['content_source_voxels_occ'].append(coord_occ_r[occ_mask].cpu().numpy())
                        guide_mask = coord_dweight_s > 0
                        voxels_dict['content_source_voxels_guide'].append(world_coord[guide_mask.cpu().numpy()])
                        voxels_dict['content_source_voxels_dweight'].append(coord_dweight_s[guide_mask].cpu().numpy())

                    # latent Visualization Complete
                    continue

                # -------- voxel (64^3) visualization (original) --------
                edit_target_coords = guidance_info.get('edit_target_voxels_coord', [])
                coords_all = []
                occ_all = []
                guide_coords_all = []
                dweight_all = []
                for i, coords_t in enumerate(edit_target_coords):
                    if len(coords_t) > 0:
                        world_coord = _voxel_to_world(np.array(coords_t), resolution)
                        target_coords_tensor = torch.tensor(coords_t, device=ss_guided.device, dtype=torch.long)
                        target_coords_occ = ss_guided[b, 0, target_coords_tensor[:, 0], target_coords_tensor[:, 1], target_coords_tensor[:, 2]]
                        if dweight_edit is not None:
                            target_coords_dweight = dweight_edit[i]
                        else:
                            target_coords_dweight = d_to_target_map_voxels[target_coords_tensor[:, 0], target_coords_tensor[:, 1], target_coords_tensor[:, 2]]
                            target_coords_dweight = 1 - target_coords_dweight
                        occ_mask = target_coords_occ > 0
                        world_coord_ = world_coord[occ_mask.cpu().numpy()]
                        target_coords_occ = target_coords_occ[occ_mask]
                        guide_mask = target_coords_dweight > 0
                        world_coord_guided = world_coord[guide_mask.cpu().numpy()]
                        target_coords_dweight = target_coords_dweight[guide_mask]
                        # world_coord_guided = world_coord
                        # target_coords_dweight = target_coords_dweight
                        coords_all.append(world_coord_)
                        occ_all.append(target_coords_occ.cpu().numpy())
                        guide_coords_all.append(world_coord_guided)
                        dweight_all.append(target_coords_dweight.cpu().numpy())
                coords_all = np.concatenate(coords_all, axis=0)
                occ_all = np.concatenate(occ_all, axis=0)
                guide_coords_all = np.concatenate(guide_coords_all, axis=0)
                dweight_all = np.concatenate(dweight_all, axis=0)
                voxels_dict['edit_target_voxels_world'].append(coords_all)
                voxels_dict['edit_target_voxels_occ'].append(occ_all)
                voxels_dict['edit_target_voxels_guide'].append(guide_coords_all)
                voxels_dict['edit_target_voxels_dweight'].append(dweight_all)

                coords_all = []
                occ_all = []
                guide_coords_all = []
                dweight_all = []
                edit_source_coords = guidance_info.get('edit_source_voxels_coord', [])
                for i, coords_t in enumerate(edit_source_coords):
                    if len(coords_t) > 0:
                        world_coord = _voxel_to_world(np.array(coords_t), resolution)
                        source_coords_tensor = torch.tensor(coords_t, device=ss_ref.device, dtype=torch.long)
                        source_coords_occ = ss_ref[b, 0, source_coords_tensor[:, 0], source_coords_tensor[:, 1], source_coords_tensor[:, 2]]
                        if dweight_edit is not None:
                            source_coords_dweight = dweight_edit[i]
                        else:
                            source_coords_dweight = d_to_source_map_voxels[source_coords_tensor[:, 0], source_coords_tensor[:, 1], source_coords_tensor[:, 2]]
                            source_coords_dweight = 1 - source_coords_dweight
                        occ_mask = source_coords_occ > 0
                        world_coord_ = world_coord[occ_mask.cpu().numpy()]
                        source_coords_occ = source_coords_occ[occ_mask]
                        guide_mask = source_coords_dweight > 0
                        world_coord_guided = world_coord[guide_mask.cpu().numpy()]
                        source_coords_dweight = source_coords_dweight[guide_mask]
                        # world_coord_guided = world_coord
                        # source_coords_dweight = source_coords_dweight
                        coords_all.append(world_coord_)
                        occ_all.append(source_coords_occ.cpu().numpy())
                        guide_coords_all.append(world_coord_guided)
                        dweight_all.append(source_coords_dweight.cpu().numpy())
                coords_all = np.concatenate(coords_all, axis=0)
                occ_all = np.concatenate(occ_all, axis=0)
                guide_coords_all = np.concatenate(guide_coords_all, axis=0)
                dweight_all = np.concatenate(dweight_all, axis=0)
                voxels_dict['edit_source_voxels_world'].append(coords_all)
                voxels_dict['edit_source_voxels_occ'].append(occ_all)
                voxels_dict['edit_source_voxels_guide'].append(guide_coords_all)
                voxels_dict['edit_source_voxels_dweight'].append(dweight_all)

                content_coords = guidance_info.get('content_voxels_coord', [])
                # Add content coordinates to visualization
                if len(content_coords) > 0:
                    world_coord = _voxel_to_world(np.array(content_coords), resolution)
                    coord_tensor = torch.tensor(content_coords, device=ss_guided.device, dtype=torch.long)
                    coord_occ = ss_guided[b, 0, coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]]
                    if dweight_content is not None:
                        coord_dweight = dweight_content
                    else:
                        # Recompute dweight_content if not available
                        # coord_dweight = (d_to_target_map_voxels[coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]] * \
                        #     d_to_source_map_voxels[coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]])
                        # coord_dweight = (1 - d_to_target_map_voxels[coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]]) * \
                        #     (1 - d_to_source_map_voxels[coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]])
                        coord_dweight = d_to_target_map_voxels[coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]]
                    occ_mask = coord_occ > 0
                    voxels_dict['content_target_voxels_world'].append(world_coord[occ_mask.cpu().numpy()])
                    voxels_dict['content_target_voxels_occ'].append(coord_occ[occ_mask].cpu().numpy())
                    guide_mask = coord_dweight > 0
                    voxels_dict['content_target_voxels_guide'].append(world_coord[guide_mask.cpu().numpy()])
                    voxels_dict['content_target_voxels_dweight'].append(coord_dweight[guide_mask].cpu().numpy())

                    coord_occ = ss_ref[b, 0, coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]]
                    if dweight_content is not None:
                        coord_dweight = dweight_content
                    else:
                        coord_dweight = d_to_source_map_voxels[coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]]
                    occ_mask = coord_occ > 0
                    voxels_dict['content_source_voxels_world'].append(world_coord[occ_mask.cpu().numpy()])
                    voxels_dict['content_source_voxels_occ'].append(coord_occ[occ_mask].cpu().numpy())
                    guide_mask = coord_dweight > 0
                    voxels_dict['content_source_voxels_guide'].append(world_coord[guide_mask.cpu().numpy()])
                    voxels_dict['content_source_voxels_dweight'].append(coord_dweight[guide_mask].cpu().numpy())

                non_overlapping_source_coords = guidance_info.get('non_overlapping_source_voxels_coord', [])
                if len(non_overlapping_source_coords) > 0:
                    world_coord = _voxel_to_world(np.array(non_overlapping_source_coords), resolution)
                    coord_tensor = torch.tensor(non_overlapping_source_coords, device=ss_guided.device, dtype=torch.long)
                    coord_occ = ss_guided[b, 0, coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]]
                    occ_mask = coord_occ > 0
                    voxels_dict['occ_penalty_voxels_world'].append(world_coord[occ_mask.cpu().numpy()])
                    voxels_dict['occ_penalty_voxels_occ'].append(coord_occ[occ_mask].cpu().numpy())

                # Fill in the standard occupancy visualization data
                if len(occupied_coords_guided) > 0:
                    world_coord = _voxel_to_world(occupied_coords_guided, resolution)
                    coord_tensor = torch.tensor(occupied_coords_guided, device=ss_guided.device, dtype=torch.long)
                    coord_occ = ss_guided[b, 0, coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]]
                    voxels_dict[f'occupied_guided_voxels_world'].append(world_coord)
                    voxels_dict[f'occupied_guided_voxels_occ'].append(coord_occ.cpu().numpy())

                if len(occupied_coords_ref) > 0:
                    world_coord = _voxel_to_world(occupied_coords_ref, resolution)
                    coord_tensor = torch.tensor(occupied_coords_ref, device=ss_ref.device, dtype=torch.long)
                    coord_occ = ss_ref[b, 0, coord_tensor[:, 0], coord_tensor[:, 1], coord_tensor[:, 2]]
                    voxels_dict[f'occupied_pred_voxels_world'].append(world_coord)
                    voxels_dict[f'occupied_pred_voxels_occ'].append(coord_occ.cpu().numpy())

                voxels_dict[f'slice_guided_voxels_z0'].append(
                    ss_guided[b, 0, :, :, resolution // 2].cpu().numpy()
                )
                voxels_dict[f'slice_pred_voxels_z0'].append(
                    ss_ref[b, 0, :, :, resolution // 2].cpu().numpy()
                )

        return voxels_dict


    def _extract_dit_features(self, x: torch.Tensor, model: torch.nn.Module) -> List[torch.Tensor]:
        """Extract intermediate features from DiT blocks."""
        from ...modules.spatial import patchify, unpatchify
        
        # Prepare input (similar to model forward)
        h = patchify(x, model.patch_size)
        h = h.view(*h.shape[:2], -1).permute(0, 2, 1).contiguous()
        h = model.input_layer(h)
        h = h + model.pos_emb[None]
        
        # Create dummy timestep embedding (we're extracting features, so t doesn't matter much)
        t = torch.zeros(x.shape[0], device=x.device, dtype=torch.long)
        t_emb = model.t_embedder(t)
        if model.share_mod:
            t_emb = model.adaLN_modulation(t_emb)
        t_emb = t_emb.type(model.dtype)
        h = h.type(model.dtype)
        
        # Create dummy condition (zero conditioning)
        cond = torch.zeros(x.shape[0], model.cond_channels, device=x.device, dtype=model.dtype)
        
        # Extract features from each block
        block_features = []
        for block in model.blocks:
            h = block(h, t_emb, cond)
            
            # Convert back to spatial representation for feature extraction
            h_spatial = h.permute(0, 2, 1).view(
                h.shape[0], h.shape[2], 
                *[model.resolution // model.patch_size] * 3
            )
            h_spatial = unpatchify(h_spatial, model.patch_size).contiguous()
            block_features.append(h_spatial)
        
        return block_features


def create_drag_guidance_strategy(strategy_name: str, **kwargs) -> DragGuidance:
    """Factory function to create drag-based guidance strategies."""
    if strategy_name.startswith("drag"):
        return DragGuidance(
            neighborhood_size=kwargs.get('neighborhood_size'),
            feature_weight=kwargs.get('w_pos'),
            content_preservation_weight=kwargs.get('w_neg'),
            use_feature_supervision=kwargs.get('use_feature_supervision', False),
            source_occupancy_penalty_weight=kwargs.get('w_empty'),
            loss_as_mean=kwargs.get('loss_as_mean'),
            penalty_shrink_only=kwargs.get('penalty_shrink_only'),
            encoder=kwargs.get('encoder', None),
        )
    else:
        raise ValueError(f"Unknown drag guidance strategy: {strategy_name}")


@torch.no_grad()
def maybe_update_source_anchors_from_ss(
    self,
    ss_step: torch.Tensor,
    target_points_world: np.ndarray,
    step_idx: int,
    warmup_steps: int = 0,
    update_every_k: int = 1,
    min_improve: float = 0.0,
    threshold: float = 0.0,
    verbose: bool = True,
) -> Dict[str, Any]:
    stats = {
        "did_run": False,
        "did_update": False,
        "num_updated": 0,
        "improve_mean": 0.0,
        "improve_max": 0.0,
    }

    if self.fixed_drag_info is None:
        if verbose:
            print(f"[DynamicAnchors][Skip] fixed_drag_info is None (step={step_idx})")
        return stats
    if step_idx < warmup_steps:
        if verbose:
            print(f"[DynamicAnchors][Skip] warmup (step={step_idx} < warmup_steps={warmup_steps})")
        return stats
    if update_every_k <= 0:
        if verbose:
            print(f"[DynamicAnchors][Skip] update_every_k<=0 (update_every_k={update_every_k})")
        return stats
    if (step_idx % update_every_k) != 0:
        if verbose:
            print(f"[DynamicAnchors][Skip] not on schedule (step={step_idx}, every_k={update_every_k})")
        return stats

    stats["did_run"] = True

    batch_size = ss_step.shape[0]
    resolution = ss_step.shape[-1]

    if verbose:
        print(
            f"[DynamicAnchors][Run] step={step_idx} B={batch_size} res={resolution} "
            f"min_improve={float(min_improve)} threshold={float(threshold)}"
        )

    # -------- normalize targets to per-batch list --------
    tpw = np.asarray(target_points_world, dtype=np.float32)
    if tpw.ndim == 2:
        targets_by_batch = [tpw for _ in range(batch_size)]
    elif tpw.ndim == 3:
        if tpw.shape[0] != batch_size:
            raise ValueError(f"target_points_world batch dim {tpw.shape[0]} != ss_step batch_size {batch_size}")
        targets_by_batch = [tpw[b] for b in range(batch_size)]
    else:
        raise ValueError(f"target_points_world must have shape (N,3) or (B,N,3), got {tpw.shape}")

    occupied_coords_list = _find_occupied_voxels(ss_step, threshold=threshold)

    if verbose:
        occ_counts = [0 if (c is None) else int(len(c)) for c in occupied_coords_list]
        print(f"[DynamicAnchors][Run] occupied_counts={occ_counts}")

    total_updated = 0
    improve_vals = []

    if len(self.fixed_drag_info) != batch_size:
        raise ValueError(
            f"fixed_drag_info length {len(self.fixed_drag_info)} != batch_size {batch_size}. "
            f"Make sure template setup created per-batch drag info."
        )

    for b in range(batch_size):
        info = self.fixed_drag_info[b]
        occupied_coords = occupied_coords_list[b]
        if occupied_coords is None or len(occupied_coords) == 0:
            continue

        target_voxels = _world_to_voxel(targets_by_batch[b], resolution=resolution)
        if target_voxels.ndim == 1:
            target_voxels = target_voxels.reshape(1, -1)

        new_anchors, new_dists = self.find_nearest_occupied_voxels_vectorized(
            target_voxels, occupied_coords
        )
        new_anchors = new_anchors.astype(np.int32)
        new_dists = new_dists.astype(np.float32)

        old_dists = info.get("source_anchor_dists", None)

        if old_dists is not None:
            improve_all = (old_dists - new_dists)
            if verbose:
                print(
                    f"[DynamicAnchors][Check] b={b} "
                    f"improve_mean={float(np.mean(improve_all)):.4f} "
                    f"improve_max={float(np.max(improve_all)):.4f} "
                    f"num_ge_min={(improve_all >= float(min_improve)).sum()}/{len(improve_all)}"
                )

        old_anchors = info.get("source_anchor_voxels", None)
        old_dists = info.get("source_anchor_dists", None)

        if old_anchors is None or old_dists is None:
            info["source_anchor_voxels"] = new_anchors
            info["source_anchor_dists"] = new_dists
            total_updated += len(new_dists)
            improve_vals.extend([0.0] * len(new_dists))
        else:
            improve = (old_dists - new_dists)
            mask = improve >= float(min_improve)
            num_up = int(mask.sum())
            if num_up > 0:
                old_anchors = old_anchors.copy()
                old_dists = old_dists.copy()
                old_anchors[mask] = new_anchors[mask]
                old_dists[mask] = new_dists[mask]
                info["source_anchor_voxels"] = old_anchors
                info["source_anchor_dists"] = old_dists
                total_updated += num_up
                improve_vals.extend(improve[mask].tolist())

        # --------- IMPORTANT: rebuild voxel drag info from UPDATED anchors ----------
        anchors_now = info.get("source_anchor_voxels", None)
        if anchors_now is not None:
            rebuilt_voxel = self._rebuild_voxel_drag_info_from_anchors(
                device=ss_step.device,
                target_voxels=target_voxels.astype(np.int32),
                source_anchor_voxels=np.asarray(anchors_now, dtype=np.int32),
                resolution=int(resolution),
            )
            info.update(rebuilt_voxel)

            # If this run is feature-mode (or you want feature vis), also rebuild feature fields
            # Heuristic: if fixed_drag_info was created in feature mode, these keys exist.
            if info.get("edit_target_features_coord", None) is not None:
                rebuilt_feat = self._rebuild_feature_drag_info_from_anchors(
                    device=ss_step.device,
                    target_voxels=target_voxels.astype(np.int32),
                    source_anchor_voxels=np.asarray(anchors_now, dtype=np.int32),
                    voxel_resolution=int(resolution),
                    feature_resolution=16,
                )
                info.update(rebuilt_feat)

    if total_updated > 0:
        stats["did_update"] = True
        stats["num_updated"] = total_updated
        stats["improve_mean"] = float(np.mean(improve_vals)) if len(improve_vals) > 0 else 0.0
        stats["improve_max"] = float(np.max(improve_vals)) if len(improve_vals) > 0 else 0.0

        if verbose:
            print(
                f"[DynamicAnchors] step={step_idx} updated={total_updated} "
                f"improve_mean={stats['improve_mean']:.3f} improve_max={stats['improve_max']:.3f} "
                f"(warmup={warmup_steps}, every_k={update_every_k}, min_improve={min_improve}, B={batch_size})"
            )
    else:
        if verbose and stats["did_run"]:
            print(
                f"[DynamicAnchors][NoUpdate] step={step_idx} "
                f"(warmup={warmup_steps}, every_k={update_every_k}, min_improve={min_improve}, B={batch_size})"
            )

    return stats