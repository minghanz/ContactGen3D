"""
Voxel guidance classes for flow matching diffusion models.
"""

import torch
import numpy as np
from typing import Optional, Dict, List, Any
from abc import ABC, abstractmethod

def _voxel_to_world(voxel_coords, resolution=64):
    """Convert voxel indices to world coordinates."""
    world_coords = (voxel_coords + 0.5) / resolution - 0.5
    return world_coords.astype(np.float32)

def _world_to_voxel(world_coords, resolution=64):
    """Convert world coordinates to voxel indices."""
    voxel_coords = (world_coords + 0.5) * resolution
    voxel_coords = np.clip(voxel_coords, 0, resolution - 1).astype(np.int32)
    return voxel_coords

def _get_line_voxels(start_voxel, end_voxel):
    """Get all voxel coordinates on the line between start and end voxels using 3D Bresenham algorithm."""
    def bresenham_3d(start, end):
        """3D Bresenham line algorithm"""
        x0, y0, z0 = start
        x1, y1, z1 = end
        
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        dz = abs(z1 - z0)
        
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        sz = 1 if z0 < z1 else -1
        
        # Determine which axis has the longest distance
        if dx >= dy and dx >= dz:
            err_1 = dy - dx
            err_2 = dz - dx
            for i in range(dx + 1):
                yield (x0, y0, z0)
                if err_1 > 0:
                    y0 += sy
                    err_1 -= dx
                if err_2 > 0:
                    z0 += sz
                    err_2 -= dx
                err_1 += dy
                err_2 += dz
                x0 += sx
        elif dy >= dx and dy >= dz:
            err_1 = dx - dy
            err_2 = dz - dy
            for i in range(dy + 1):
                yield (x0, y0, z0)
                if err_1 > 0:
                    x0 += sx
                    err_1 -= dy
                if err_2 > 0:
                    z0 += sz
                    err_2 -= dy
                err_1 += dx
                err_2 += dz
                y0 += sy
        else:
            err_1 = dy - dz
            err_2 = dx - dz
            for i in range(dz + 1):
                yield (x0, y0, z0)
                if err_1 > 0:
                    y0 += sy
                    err_1 -= dz
                if err_2 > 0:
                    x0 += sx
                    err_2 -= dz
                err_1 += dy
                err_2 += dx
                z0 += sz
    
    return list(bresenham_3d(start_voxel, end_voxel))

@torch.no_grad()
def _find_occupied_voxels(ss, threshold=0.0):
    """Find all occupied voxels in the occupancy grid."""
    batch_size = ss.shape[0]
    occupied_mask = ss > threshold  # [B, 1, H, W, D]
    
    occupied_coords_list = []
    for b in range(batch_size):
        occupied_coords = torch.nonzero(occupied_mask[b, 0], as_tuple=False)  # [N, 3]
        occupied_coords_list.append(occupied_coords.detach().cpu().numpy())
    
    return occupied_coords_list

def _ray_cast_to_first_occupied(target_voxel, direction, voxel_grid, max_distance=None, all_voxels=False):
    """Cast a ray from target_voxel in given direction until hitting first occupied voxel.
    
    Args:
        target_voxel: starting voxel coordinates [3]
        direction: direction vector [3] (will be normalized)
        voxel_grid: occupancy grid [H, W, D] (numpy array or tensor)
        max_distance: maximum distance to cast (in voxel units)
        all_voxels: if True, return all voxels along the ray; if False, stop at first occupied
        
    Returns:
        list of voxel coordinates along the ray until first occupied voxel (or all if all_voxels=True)
    """
    resolution = voxel_grid.shape[0]
    if max_distance is None:
        max_distance = resolution * np.sqrt(3)  # Diagonal of the grid
    
    # Normalize direction
    direction = np.array(direction, dtype=np.float32)
    direction_norm = np.linalg.norm(direction)
    if direction_norm < 1e-8:
        return [tuple(target_voxel)]
    direction = direction / direction_norm
    
    # More efficient vectorized approach using interpolation
    step_size = 0.3  # Smaller step for better accuracy
    num_steps = int(max_distance / step_size) + 1
    
    # Generate all positions along the ray at once
    t_values = np.arange(0, num_steps) * step_size
    start_pos = np.array(target_voxel, dtype=np.float32)
    
    # Vectorized position calculation: start + t * direction
    positions = start_pos[None, :] + t_values[:, None] * direction[None, :]
    
    # Convert to voxel coordinates
    voxel_positions = np.round(positions).astype(np.int32)
    
    # Filter out-of-bounds positions
    valid_mask = (
        (voxel_positions >= 0).all(axis=1) & 
        (voxel_positions < resolution).all(axis=1)
    )
    valid_positions = voxel_positions[valid_mask]
    
    if len(valid_positions) == 0:
        return [tuple(target_voxel)]
    
    # Remove duplicates while preserving order
    unique_positions = []
    seen = set()
    first_occupied_found = False
    
    for pos in valid_positions:
        pos_tuple = tuple(pos)
        if pos_tuple not in seen:
            # Check if this voxel is occupied
            if voxel_grid[pos[0], pos[1], pos[2]] > 0:
                first_occupied_found = True
                if not all_voxels:  # Only break if we want to stop at first occupied
                    break
                else:
                    seen.add(pos_tuple)
                    unique_positions.append(pos_tuple)
            
            if not all_voxels:
                seen.add(pos_tuple)
                unique_positions.append(pos_tuple)
    
    # If no occupied voxel found and no valid positions, return target voxel
    if not first_occupied_found and len(unique_positions) == 0:
        return [tuple(target_voxel)]
    
    return unique_positions

def _ray_cast_to_first_occupied_torch(target_voxel, direction, voxel_grid_tensor, max_distance=None, all_voxels=False):
    """CUDA-optimized ray casting using torch tensors.
    
    This version is more efficient when working with GPU tensors as it avoids
    CPU-GPU transfers and uses vectorized torch operations.
    
    Args:
        target_voxel: starting voxel coordinates [3]
        direction: direction vector [3] (will be normalized)
        voxel_grid_tensor: occupancy grid tensor [H, W, D]
        max_distance: maximum distance to cast (in voxel units)
        all_voxels: if True, return all voxels along the ray; if False, stop at first occupied
    """
    device = voxel_grid_tensor.device
    resolution = voxel_grid_tensor.shape[0]
    
    if max_distance is None:
        max_distance = resolution * np.sqrt(3)
    
    # Convert inputs to tensors
    target_tensor = torch.tensor(target_voxel, dtype=torch.float32, device=device)
    direction_tensor = torch.tensor(direction, dtype=torch.float32, device=device)
    
    # Normalize direction
    direction_norm = torch.norm(direction_tensor)
    if direction_norm < 1e-8:
        return [tuple(target_voxel)]
    direction_tensor = direction_tensor / direction_norm
    
    # Vectorized ray generation
    step_size = 0.3
    num_steps = int(max_distance / step_size) + 1
    t_values = torch.arange(0, num_steps, dtype=torch.float32, device=device) * step_size
    
    # positions: [num_steps, 3]
    positions = target_tensor[None, :] + t_values[:, None] * direction_tensor[None, :]
    
    # Convert to voxel coordinates
    voxel_positions = torch.round(positions).long()
    
    # Filter valid positions
    valid_mask = (
        (voxel_positions >= 0).all(dim=1) & 
        (voxel_positions < resolution).all(dim=1)
    )
    valid_positions = voxel_positions[valid_mask]
    
    if len(valid_positions) == 0:
        return [tuple(target_voxel)]
    
    # Remove duplicates and find first occupied
    unique_positions = []
    seen = set()
    
    for pos in valid_positions:
        pos_tuple = tuple(pos.detach().cpu().numpy())
        if pos_tuple not in seen:
            # Check occupancy
            if voxel_grid_tensor[pos[0], pos[1], pos[2]] > 0:
                if not all_voxels:  # Only break if we want to stop at first occupied
                    break
                else:
                    seen.add(pos_tuple)
                    unique_positions.append(pos_tuple)
            
            if not all_voxels:
                seen.add(pos_tuple)
                unique_positions.append(pos_tuple)
    
    return unique_positions if unique_positions else [tuple(target_voxel)]

class VoxelGuidanceBase(ABC):
    """Base class for voxel guidance strategies."""
    
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def compute_guidance_voxels(self, ss: torch.Tensor, target_voxels: np.ndarray, 
                               batch_idx: int = 0, occupied_coords_list: Optional[List] = None,
                               target_direction: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Compute voxels that should be encouraged to be occupied.
        
        Args:
            ss: occupancy grid [B, 1, H, W, D]
            target_voxels: target voxel coordinates [N, 3] where N is number of target points
            batch_idx: batch index to process
            occupied_coords_list: pre-computed occupied coordinates for all batches (for efficiency)
            target_direction: optional direction vector [N, 3] indicating contact direction for each target
            
        Returns:
            Dictionary containing guidance voxels and metadata
        """
        pass
    
    def apply_guidance(self, pred_x_0: torch.Tensor, decoder, target_point: np.ndarray,
                      guidance_strength: float, target_direction: Optional[np.ndarray] = None, **kwargs) -> tuple:
        """Apply guidance to encourage occupancy at computed voxels.
        
        Args:
            pred_x_0: predicted x_0 tensor
            decoder: decoder function to convert latent to voxel occupancy
            target_point: target point(s) in world coordinates [-0.5, 0.5]. Can be:
                         - Single point [3] for backward compatibility
                         - Multiple points [N, 3] where N is number of target points
            guidance_strength: strength of the guidance loss
            target_direction: optional direction vector(s) indicating contact direction. Can be:
                            - Single direction [3] for single target
                            - Multiple directions [N, 3] for N targets
            
        Returns:
            (guided_pred_x_0, voxels_dict)
        """
        # Enable gradient computation
        pred_x_0_guided = pred_x_0.clone().requires_grad_(True)
        
        with torch.enable_grad():
            # Decode to voxel occupancy
            ss = decoder(pred_x_0_guided)  # [B, 1, 64, 64, 64]
            
            # Convert target point(s) to voxel indices - _world_to_voxel handles both single and multiple points
            target_voxels = _world_to_voxel(target_point, resolution=ss.shape[-1])
            
            # Convert target direction to voxel space if provided
            target_direction_voxel = None
            if target_direction is not None:
                # Direction vectors don't need coordinate transformation, just normalization
                target_direction_voxel = np.array(target_direction, dtype=np.float32)
                if target_direction_voxel.ndim == 1:
                    target_direction_voxel = target_direction_voxel.reshape(1, -1)
                # Normalize each direction vector
                norms = np.linalg.norm(target_direction_voxel, axis=1, keepdims=True)
                target_direction_voxel = target_direction_voxel / (norms + 1e-8)
            
            batch_size = ss.shape[0]
            total_loss = 0.0
            total_main_loss = 0.0
            total_opposite_loss = 0.0
            
            # Store all guidance information for visualization
            all_guidance_info = []
            
            # Find occupied voxels once for all batches (efficiency fix)
            all_occupied_coords = _find_occupied_voxels(ss)
            
            for b in range(batch_size):
                # Compute guidance voxels for this batch, passing pre-computed occupied coords
                guidance_info = self.compute_guidance_voxels(ss, target_voxels, b, all_occupied_coords, target_direction_voxel)
                all_guidance_info.append(guidance_info)

                guidance_voxels = guidance_info.get('guidance_voxels', [])
                opposite_guidance_voxels = guidance_info.get('opposite_guidance_voxels', [])
                w_pos = getattr(self, 'w_pos', 1.0)
                w_neg = getattr(self, 'w_neg', 1.0)

                batch_loss = 0.0
                
                # Main guidance loss (encourage occupancy)
                if len(guidance_voxels) > 0 and w_pos > 0:
                    # Convert to tensor
                    guidance_voxels_tensor = torch.tensor(
                        guidance_voxels, device=ss.device, dtype=torch.long
                    )
                    
                    # Extract occupancy values
                    guidance_occupancy = ss[b, 0, 
                                          guidance_voxels_tensor[:, 0],
                                          guidance_voxels_tensor[:, 1], 
                                          guidance_voxels_tensor[:, 2]]
                    
                    # Calculate loss (encourage occupancy)
                    # main_loss = -torch.mean(torch.log(torch.sigmoid(guidance_occupancy) + 1e-8))
                    guidance_occupancy = torch.clamp_max(guidance_occupancy, max=1.0)
                    main_loss = torch.mean((guidance_occupancy-1)**2) * 0.0001 * len(guidance_voxels)
                    total_main_loss += main_loss
                    batch_loss += main_loss * w_pos

                # Opposite guidance loss (penalize occupancy)
                if len(opposite_guidance_voxels) > 0 and w_neg > 0:
                    opposite_voxels_tensor = torch.tensor(
                        opposite_guidance_voxels, device=ss.device, dtype=torch.long
                    )
                    
                    opposite_occupancy = ss[b, 0, 
                                          opposite_voxels_tensor[:, 0],
                                          opposite_voxels_tensor[:, 1], 
                                          opposite_voxels_tensor[:, 2]]
                    
                    # Calculate penalty loss (penalize occupancy)
                    # opposite_loss = torch.mean(torch.log(torch.sigmoid(opposite_occupancy) + 1e-8))
                    opposite_occupancy = torch.clamp_min(opposite_occupancy, min=-1.0)
                    opposite_loss = torch.mean((opposite_occupancy+1)**2) * 0.0001 * len(opposite_guidance_voxels)
                    total_opposite_loss += opposite_loss
                    batch_loss += opposite_loss * w_neg

                total_loss += batch_loss
            
            occupancy_loss = total_loss / batch_size
            main_loss = total_main_loss / batch_size
            opposite_loss = total_opposite_loss / batch_size

        # Backpropagate to get gradient
        if isinstance(occupancy_loss, float):
            occupancy_loss = torch.tensor(occupancy_loss, device=pred_x_0.device)
            grad = torch.zeros_like(pred_x_0_guided)
            print("Warning: occupancy_loss is a float, using zero gradient.")
        else:
            grad = torch.autograd.grad(occupancy_loss, pred_x_0_guided, retain_graph=False)[0]
        
        # Apply guidance
        pred_x_0_guided = pred_x_0 - guidance_strength * grad

        # Create visualization dictionary
        voxels_dict = self._create_visualization_dict(
            decoder, pred_x_0_guided, all_guidance_info, target_point, 
            pred_x_0_for_guidance_voxels=pred_x_0
        )
        loss_dict = {
            "loss_occ": occupancy_loss.item() if isinstance(occupancy_loss, torch.Tensor) else occupancy_loss,
            "loss_convex": main_loss.item() if isinstance(main_loss, torch.Tensor) else main_loss,
            "loss_opposite": opposite_loss.item() if isinstance(opposite_loss, torch.Tensor) else opposite_loss,
            "main_loss_name": "loss_occ",
        }

        print(f"{self.name} guidance loss: {occupancy_loss.item():.4f}, {main_loss=:.4f}, {opposite_loss=:.4f}, {len(guidance_voxels)=}, {len(opposite_guidance_voxels)=}")

        total_distance_sum, nearest_distances, nearest_voxels = \
            self._compute_nearest_dist_error(ss, all_guidance_info)
        total_occupancy_loss, occupancy_losses, ray_coords_list = \
            self._compute_contact_occupancy_error(ss, all_guidance_info)
        error_dict = {
            'error_nn_distance': total_distance_sum,
            'error_occupancy': total_occupancy_loss,
            'error_contact': total_distance_sum + total_occupancy_loss,
        }
        #print error dict with :.4f
        print("error_dict:", {k: f"{v:.4f}" for k, v in error_dict.items()})

        return pred_x_0_guided.detach(), voxels_dict, loss_dict, error_dict

    def _create_visualization_dict(self, decoder, pred_x_0: torch.Tensor,
                                   guidance_info_list: Optional[List[Dict]] = None, 
                                   target_point: Optional[np.ndarray] = None, 
                                   prefix: Optional[str] = None, 
                                   pred_x_0_for_guidance_voxels: Optional[torch.Tensor] = None) -> Dict:
        """Create visualization dictionary for rendering."""
        with torch.no_grad():
            ss = decoder(pred_x_0)
            ss_for_guidance_voxels = ss
            if pred_x_0_for_guidance_voxels is not None:
                ss_for_guidance_voxels = decoder(pred_x_0_for_guidance_voxels)
            if torch.isnan(ss).any():
                print("Warning: NaN values in decoded occupancy grid. Visualization may not be accurate.")
            resolution = ss.shape[-1]
            
            # Find all occupied voxels after guidance
            occupied_coords_list = _find_occupied_voxels(ss)

            if guidance_info_list is None:
                guidance_info_list = [{} for _ in range(ss.shape[0])]
                prefix = 'pred' if prefix is None else prefix
                voxels_dict = {
                    f'occupied_{prefix}_voxels_world': [],
                    f'occupied_{prefix}_voxels_occ': [],
                    f'slice_{prefix}_voxels_z0': [],
                }
            else:
                prefix = 'guided' if prefix is None else prefix
                voxels_dict = {
                    'target_point': target_point,
                    'guidance_voxels_world': [],
                    'guidance_voxels_occ': [],
                    'opposite_guidance_voxels_world': [],
                    'opposite_guidance_voxels_occ': [],
                    'guidance_info': guidance_info_list,
                    f'occupied_{prefix}_voxels_world': [],
                    f'occupied_{prefix}_voxels_occ': [],
                    f'slice_{prefix}_voxels_z0': [],
                }

            for b, (guidance_info, occupied_coords) in enumerate(zip(guidance_info_list, occupied_coords_list)):
                # Guidance voxels
                guidance_voxels = guidance_info.get('guidance_voxels', [])
                if len(guidance_voxels) > 0:
                    guidance_world = _voxel_to_world(np.array(guidance_voxels), resolution)
                    guidance_voxels_tensor = torch.tensor(guidance_voxels, device=ss.device, dtype=torch.long)
                    guidance_occ = ss_for_guidance_voxels[b, 0, guidance_voxels_tensor[:, 0], 
                                    guidance_voxels_tensor[:, 1], guidance_voxels_tensor[:, 2]]
                    voxels_dict['guidance_voxels_world'].append(guidance_world)
                    voxels_dict['guidance_voxels_occ'].append(guidance_occ.cpu().numpy())

                opposite_guidance_voxels = guidance_info.get('opposite_guidance_voxels', [])
                if len(opposite_guidance_voxels) > 0:
                    opposite_world = _voxel_to_world(np.array(opposite_guidance_voxels), resolution)
                    opposite_voxels_tensor = torch.tensor(opposite_guidance_voxels, device=ss.device, dtype=torch.long)
                    opposite_occ = ss_for_guidance_voxels[b, 0, opposite_voxels_tensor[:, 0], 
                                    opposite_voxels_tensor[:, 1], opposite_voxels_tensor[:, 2]]
                    voxels_dict['opposite_guidance_voxels_world'].append(opposite_world)
                    voxels_dict['opposite_guidance_voxels_occ'].append(opposite_occ.cpu().numpy())
                
                # All occupied voxels after guidance
                if len(occupied_coords) > 0:
                    occupied_world = _voxel_to_world(occupied_coords, resolution)
                    occupied_occ = ss[b, 0, occupied_coords[:, 0], occupied_coords[:, 1], occupied_coords[:, 2]]
                    voxels_dict[f'occupied_{prefix}_voxels_world'].append(occupied_world)
                    voxels_dict[f'occupied_{prefix}_voxels_occ'].append(occupied_occ.cpu().numpy())
                else:
                    voxels_dict[f'occupied_{prefix}_voxels_world'].append(np.array([]).reshape(0, 3))
                    voxels_dict[f'occupied_{prefix}_voxels_occ'].append(np.array([]))

                voxels_dict[f'slice_{prefix}_voxels_z0'].append(
                    ss[b, 0, :, :, resolution // 2].cpu().numpy()
                )

            return voxels_dict
    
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
        
        total_distance_sum = 0.0
        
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
            total_distance_sum += min_distances.sum().item()

        return total_distance_sum, nearest_distances, nearest_voxels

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

        total_occupancy_loss = occupancy_losses.sum().item()
        return total_occupancy_loss, occupancy_losses, ray_coords_list

    def get_strategy_name(self) -> str:
        """Get the name of this guidance strategy."""
        return self.name

class NearestVoxelLineGuidance(VoxelGuidanceBase):
    """Original guidance: line to nearest occupied voxel."""
    
    def __init__(self):
        super().__init__("nearest_line")
    
    def compute_guidance_voxels(self, ss: torch.Tensor, target_voxels: np.ndarray, 
                               batch_idx: int = 0, occupied_coords_list: Optional[List] = None,
                               target_direction: Optional[np.ndarray] = None) -> Dict[str, Any]:
        # Use pre-computed occupied coords if available, otherwise compute
        occupied_coords = occupied_coords_list[batch_idx]
        
        # Handle both single and multiple target voxels
        if target_voxels.ndim == 1:
            # Single target voxel
            target_voxels = target_voxels.reshape(1, -1)
        
        if len(occupied_coords) == 0:
            return {
                'guidance_voxels': [tuple(voxel) for voxel in target_voxels],
                'target_voxels': target_voxels,
                # 'nearest_voxels': target_voxels.tolist(),
                # 'line_voxels': [[tuple(voxel)] for voxel in target_voxels],
                # 'num_targets': len(target_voxels)
            }
        
        # Parallel nearest voxel finding using broadcasting
        # target_voxels: [N, 3], occupied_coords: [M, 3]
        target_tensor = torch.tensor(target_voxels, device=ss.device, dtype=torch.float32)  # [N, 3]
        occupied_tensor = torch.tensor(occupied_coords, device=ss.device, dtype=torch.float32)  # [M, 3]
        
        # Compute distances from all targets to all occupied voxels: [N, M]
        distances = torch.cdist(target_tensor, occupied_tensor, p=2)  # [N, M]
        
        # Find nearest occupied voxel for each target
        nearest_indices = torch.argmin(distances, dim=1)  # [N]
        nearest_voxels = occupied_coords[nearest_indices.detach().cpu().numpy()]  # [N, 3]
        
        all_guidance_voxels = []
        all_line_voxels = []
        
        # _get_line_voxels is inherently sequential, but we can optimize the filtering
        for i, (target_voxel, nearest_voxel) in enumerate(zip(target_voxels, nearest_voxels)):
            # Get line voxels (this part is sequential)
            line_voxels = _get_line_voxels(target_voxel, nearest_voxel)
            all_line_voxels.append(line_voxels)
        
        # Parallel filtering of valid voxels
        if all_line_voxels:
            # Flatten all line voxels and filter in batch
            all_voxels_flat = []
            voxel_counts = []
            for line_voxels in all_line_voxels:
                all_voxels_flat.extend(line_voxels)
                voxel_counts.append(len(line_voxels))
            
            if all_voxels_flat:
                # Vectorized validity check
                voxels_array = np.array(all_voxels_flat)  # [Total, 3]
                valid_mask = (
                    (voxels_array[:, 0] >= 0) & (voxels_array[:, 0] < ss.shape[2]) &
                    (voxels_array[:, 1] >= 0) & (voxels_array[:, 1] < ss.shape[3]) &
                    (voxels_array[:, 2] >= 0) & (voxels_array[:, 2] < ss.shape[4])
                )
                valid_voxels_flat = voxels_array[valid_mask]
                all_guidance_voxels.extend([tuple(v) for v in valid_voxels_flat])
        
        # Remove duplicate guidance voxels
        unique_guidance_voxels = []
        seen = set()
        for voxel in all_guidance_voxels:
            if voxel not in seen:
                unique_guidance_voxels.append(voxel)
                seen.add(voxel)
        
        return {
            'guidance_voxels': unique_guidance_voxels,
            'target_voxels': target_voxels,
            # 'nearest_voxels': nearest_voxels.tolist(),
            # 'line_voxels': all_line_voxels,
            # 'num_targets': len(target_voxels)
        }

class SampledRayGuidance(VoxelGuidanceBase):
    """New guidance: rays from target to sampled occupied voxels, stopping at first occupied voxel."""
    
    def __init__(self, num_rays: int = 100, max_ray_length: Optional[float] = None, 
                 w_pos: float = 1.0, w_neg: float = 1.0):
        super().__init__("sampled_ray")
        self.num_rays = num_rays
        self.max_ray_length = max_ray_length
        self.w_pos = w_pos
        self.w_neg = w_neg

    def compute_guidance_voxels(self, ss: torch.Tensor, target_voxels: np.ndarray, 
                               batch_idx: int = 0, occupied_coords_list: Optional[List] = None,
                               target_direction: Optional[np.ndarray] = None) -> Dict[str, Any]:
        # Use pre-computed occupied coords if available, otherwise compute
        occupied_coords = occupied_coords_list[batch_idx]
        
        # Handle both single and multiple target voxels
        if target_voxels.ndim == 1:
            # Single target voxel
            target_voxels = target_voxels.reshape(1, -1)
        
        if len(occupied_coords) == 0:
            return {
                'guidance_voxels': [tuple(voxel) for voxel in target_voxels],
                'target_voxels': target_voxels,
                # 'sampled_voxels': [],
                # 'ray_info': [],
                # 'num_targets': len(target_voxels)
            }
        
        # Vectorized filtering and sampling based on target direction
        if target_direction is not None:
            sampled_voxels = [np.array([]).reshape(0, 3)] * len(target_voxels)
            opposite_sampled_voxels = [np.array([]).reshape(0, 3)] * len(target_voxels)
            
            for target_idx, target_voxel in enumerate(target_voxels):
                target_dir = target_direction[target_idx] if target_direction.ndim > 1 else target_direction
                # Vectorized computation of ray directions: [M, 3] - [3] = [M, 3]
                ray_directions = occupied_coords.astype(np.float32) - target_voxel.astype(np.float32)
                
                # Vectorized normalization
                ray_norms = np.linalg.norm(ray_directions, axis=1)  # [M]
                valid_mask = ray_norms > 1e-8
                
                if not np.any(valid_mask):
                    continue
                    
                ray_directions_normalized = ray_directions[valid_mask] / ray_norms[valid_mask, np.newaxis]
                valid_occupied_coords = occupied_coords[valid_mask]
                
                # Vectorized dot product: [M, 3] @ [3] = [M]
                dot_products = np.dot(ray_directions_normalized, target_dir)
                angles_deg = np.arccos(np.clip(dot_products, -1.0, 1.0)) * 180.0 / np.pi
                
                # Filter voxels within 60 degrees
                if self.w_pos > 0:
                    within_pos_mask = angles_deg <= 60
                    valid_voxels = valid_occupied_coords[within_pos_mask]
                    
                    # Sample from valid voxels
                    if len(valid_voxels) > 0:
                        num_samples_target = min(self.num_rays, len(valid_voxels))
                        if num_samples_target == len(valid_voxels):
                            sampled_voxels[target_idx] = valid_voxels
                        else:
                            sampled_indices = np.random.choice(len(valid_voxels), num_samples_target, replace=False)
                            sampled_voxels[target_idx] = valid_voxels[sampled_indices]

                # Handle opposite rays if enabled
                if self.w_neg > 0:
                    opposite_mask = angles_deg > 120
                    opposite_voxels = valid_occupied_coords[opposite_mask]
                    
                    if len(opposite_voxels) > 0:
                        num_opposite_samples = min(self.num_rays, len(opposite_voxels))
                        if num_opposite_samples == len(opposite_voxels):
                            opposite_sampled_voxels[target_idx] = opposite_voxels
                        else:
                            opposite_indices = np.random.choice(len(opposite_voxels), num_opposite_samples, replace=False)
                            opposite_sampled_voxels[target_idx] = opposite_voxels[opposite_indices]

        else:
            # No target direction provided, sample normally
            num_samples = min(self.num_rays, len(occupied_coords))
            if num_samples == len(occupied_coords):
                sampled_indices = np.arange(len(occupied_coords))
            else:
                sampled_indices = np.random.choice(len(occupied_coords), num_samples, replace=False)
            
            sampled_voxels = occupied_coords[sampled_indices]
            opposite_sampled_voxels = np.array([]).reshape(0, 3)
        
        # Cast rays and collect all guidance voxels
        all_guidance_voxels = []
        all_ray_info = []
        opposite_guidance_voxels = []
        
        # Use torch-optimized ray casting if voxel grid is a tensor, otherwise numpy
        use_torch_optimization = hasattr(ss, 'device') and ss.device.type == 'cuda'
        
        if self.w_pos > 0:
            # Process main rays (within 90 degrees)
            for target_idx, target_voxel in enumerate(target_voxels):
                if target_direction is not None:
                    sampled_voxels_i = sampled_voxels[target_idx]
                else:
                    sampled_voxels_i = sampled_voxels
                for sampled_voxel in sampled_voxels_i:
                    # Compute direction from target to sampled voxel
                    direction = sampled_voxel.astype(np.float32) - target_voxel.astype(np.float32)
                    
                    # Cast ray until first occupied voxel
                    if use_torch_optimization:
                        ray_voxels = _ray_cast_to_first_occupied_torch(
                            target_voxel, direction, ss[batch_idx, 0], 
                            self.max_ray_length
                        )
                    else:
                        # Convert to numpy for CPU computation
                        voxel_grid_np = ss[batch_idx, 0].detach().cpu().numpy() if hasattr(ss, 'cpu') else ss[batch_idx, 0]
                        ray_voxels = _ray_cast_to_first_occupied(
                            target_voxel, direction, voxel_grid_np, 
                            self.max_ray_length
                        )
                    
                    all_ray_info.append({
                        'direction': direction,
                        'sampled_voxel': sampled_voxel,
                        'ray_voxels': ray_voxels,
                        'target_idx': target_idx,
                        'ray_type': 'main'
                    })
                    
                    all_guidance_voxels.extend(ray_voxels)
        
        # Process opposite rays if enabled
        if self.w_neg > 0 and target_direction is not None:
            for target_idx, target_voxel in enumerate(target_voxels):
                for sampled_voxel in opposite_sampled_voxels[target_idx]:
                    direction = sampled_voxel.astype(np.float32) - target_voxel.astype(np.float32)
                    
                    if use_torch_optimization:
                        ray_voxels = _ray_cast_to_first_occupied_torch(
                            target_voxel, direction, ss[batch_idx, 0], 
                            self.max_ray_length, all_voxels=True
                        )
                    else:
                        voxel_grid_np = ss[batch_idx, 0].detach().cpu().numpy() if hasattr(ss, 'cpu') else ss[batch_idx, 0]
                        ray_voxels = _ray_cast_to_first_occupied(
                            target_voxel, direction, voxel_grid_np, 
                            self.max_ray_length, all_voxels=True
                        )
                    
                    all_ray_info.append({
                        'direction': direction,
                        'sampled_voxel': sampled_voxel,
                        'ray_voxels': ray_voxels,
                        'target_idx': target_idx,
                        'ray_type': 'opposite'
                    })
                    
                    opposite_guidance_voxels.extend(ray_voxels)
        
        # Remove duplicates for main guidance voxels
        unique_guidance_voxels = []
        seen = set()
        for voxel in all_guidance_voxels:
            if voxel not in seen:
                unique_guidance_voxels.append(voxel)
                seen.add(voxel)
        
        # Remove duplicates for opposite guidance voxels
        unique_opposite_guidance_voxels = []
        seen_opposite = set()
        for voxel in opposite_guidance_voxels:
            if voxel not in seen_opposite:
                unique_opposite_guidance_voxels.append(voxel)
                seen_opposite.add(voxel)
        
        return {
            'guidance_voxels': unique_guidance_voxels,
            'opposite_guidance_voxels': unique_opposite_guidance_voxels,
            'target_voxels': target_voxels,
            # 'sampled_voxels': sampled_voxels,
            # 'ray_info': all_ray_info,
            # 'num_rays': len([r for r in all_ray_info if r['ray_type'] == 'main']),
            # 'num_opposite_rays': len([r for r in all_ray_info if r['ray_type'] == 'opposite']),
            # 'num_targets': len(target_voxels),
            # 'has_target_direction': target_direction is not None
        }

class CombinedGuidance(VoxelGuidanceBase):
    """Combination of multiple guidance strategies."""
    
    def __init__(self, guidance_strategies: List[VoxelGuidanceBase], weights: Optional[List[float]] = None):
        super().__init__("combined")
        self.strategies = guidance_strategies
        self.weights = weights or [1.0] * len(guidance_strategies)
        assert len(self.weights) == len(self.strategies)
    
    def compute_guidance_voxels(self, ss: torch.Tensor, target_voxels: np.ndarray, 
                               batch_idx: int = 0, occupied_coords_list: Optional[List] = None,
                               target_direction: Optional[np.ndarray] = None) -> Dict[str, Any]:
        all_guidance_voxels = []
        strategy_results = {}
        
        for strategy in self.strategies:
            result = strategy.compute_guidance_voxels(ss, target_voxels, batch_idx, occupied_coords_list, target_direction)
            strategy_results[strategy.name] = result
            all_guidance_voxels.extend(result['guidance_voxels'])
        
        # Remove duplicates
        unique_guidance_voxels = []
        seen = set()
        for voxel in all_guidance_voxels:
            if voxel not in seen:
                unique_guidance_voxels.append(voxel)
                seen.add(voxel)
        
        return {
            'guidance_voxels': unique_guidance_voxels,
            'strategy_results': strategy_results,
            'num_targets': target_voxels.shape[0] if target_voxels.ndim > 1 else 1
        }
    
    def apply_guidance(self, pred_x_0: torch.Tensor, decoder, target_point: np.ndarray,
                      guidance_strength: float, target_direction: Optional[np.ndarray] = None, **kwargs) -> tuple:
        """Apply weighted combination of guidance strategies."""
        pred_x_0_guided = pred_x_0.clone().requires_grad_(True)
        
        with torch.enable_grad():
            ss = decoder(pred_x_0_guided)
            target_voxels = _world_to_voxel(target_point, resolution=ss.shape[-1])
            
            # Convert target direction to voxel space if provided
            target_direction_voxel = None
            if target_direction is not None:
                # Direction vectors don't need coordinate transformation, just normalization
                target_direction_voxel = np.array(target_direction, dtype=np.float32)
                if target_direction_voxel.ndim == 1:
                    target_direction_voxel = target_direction_voxel.reshape(1, -1)
                # Normalize each direction vector
                norms = np.linalg.norm(target_direction_voxel, axis=1, keepdims=True)
                target_direction_voxel = target_direction_voxel / (norms + 1e-8)
            
            batch_size = ss.shape[0]
            total_loss = 0.0
            
            all_guidance_info = []
            
            # Find occupied voxels once for all batches (efficiency fix)
            all_occupied_coords = _find_occupied_voxels(ss)
            
            for b in range(batch_size):
                batch_loss = 0.0
                
                # Use the combined guidance's compute_guidance_voxels method
                combined_guidance_info = self.compute_guidance_voxels(ss, target_voxels, b, all_occupied_coords, target_direction_voxel)
                strategy_results = combined_guidance_info['strategy_results']
                
                guidance_info = {'strategy_losses': {}}
                guidance_info.update(combined_guidance_info)
                
                for strategy, weight in zip(self.strategies, self.weights):
                    strategy_info = strategy_results[strategy.name]
                    guidance_voxels = strategy_info['guidance_voxels']
                    
                    if len(guidance_voxels) > 0:
                        guidance_voxels_tensor = torch.tensor(
                            guidance_voxels, device=ss.device, dtype=torch.long
                        )
                        guidance_occupancy = ss[b, 0, 
                                              guidance_voxels_tensor[:, 0],
                                              guidance_voxels_tensor[:, 1], 
                                              guidance_voxels_tensor[:, 2]]
                        
                        strategy_loss = -torch.mean(torch.log(torch.sigmoid(guidance_occupancy) + 1e-8))
                        batch_loss += weight * strategy_loss
                        guidance_info['strategy_losses'][strategy.name] = strategy_loss.item()
                
                all_guidance_info.append(guidance_info)
                total_loss += batch_loss
            
            occupancy_loss = total_loss / batch_size
        
        # Backpropagate
        grad = torch.autograd.grad(occupancy_loss, pred_x_0_guided, retain_graph=False)[0]
        pred_x_0_guided = pred_x_0 - guidance_strength * grad
        
        # Create visualization dict
        voxels_dict = self._create_combined_visualization_dict(
            all_guidance_info, target_point, decoder, pred_x_0_guided
        )
        
        print(f"{self.name} guidance loss: {occupancy_loss.item():.4f}")
        for strategy_name in all_guidance_info[0]['strategy_losses']:
            avg_loss = np.mean([info['strategy_losses'][strategy_name] for info in all_guidance_info])
            print(f"  {strategy_name}: {avg_loss:.4f}")
        
        return pred_x_0_guided.detach(), voxels_dict, occupancy_loss.item()
    
    def _create_combined_visualization_dict(self, guidance_info_list: List[Dict], 
                                          target_point: np.ndarray, decoder, pred_x_0: torch.Tensor):
        """Create visualization dictionary for combined guidance."""
        # Use the base method but add strategy-specific information
        voxels_dict = self._create_visualization_dict(decoder, pred_x_0, guidance_info_list, target_point)

        # Add strategy-specific visualization data
        for strategy in self.strategies:
            strategy_key = f"{strategy.name}_voxels"
            voxels_dict[f"{strategy_key}_world"] = []
            voxels_dict[f"{strategy_key}_occ"] = []
        
        with torch.no_grad():
            ss = decoder(pred_x_0)
            resolution = ss.shape[-1]
            
            for b, guidance_info in enumerate(guidance_info_list):
                strategy_results = guidance_info.get('strategy_results', {})
                for strategy in self.strategies:
                    strategy_info = strategy_results.get(strategy.name, {})
                    strategy_voxels = strategy_info.get('guidance_voxels', [])
                    strategy_key = f"{strategy.name}_voxels"
                    
                    if len(strategy_voxels) > 0:
                        strategy_world = _voxel_to_world(np.array(strategy_voxels), resolution)
                        strategy_voxels_tensor = torch.tensor(strategy_voxels, device=ss.device, dtype=torch.long)
                        strategy_occ = ss[b, 0, strategy_voxels_tensor[:, 0], 
                                        strategy_voxels_tensor[:, 1], strategy_voxels_tensor[:, 2]]
                        voxels_dict[f"{strategy_key}_world"].append(strategy_world)
                        voxels_dict[f"{strategy_key}_occ"].append(strategy_occ.cpu().numpy())
                    else:
                        voxels_dict[f"{strategy_key}_world"].append(np.array([]).reshape(0, 3))
                        voxels_dict[f"{strategy_key}_occ"].append(np.array([]))
        
        return voxels_dict

def create_guidance_strategy(strategy_name: str, **kwargs) -> VoxelGuidanceBase:
    """Factory function to create guidance strategies."""
    if strategy_name == "nearest_line":
        return NearestVoxelLineGuidance()
    elif strategy_name == "sampled_ray":
        return SampledRayGuidance(
            num_rays=kwargs.get('num_rays', 100),
            max_ray_length=kwargs.get('max_ray_length', None),
            w_pos=kwargs.get('w_pos', 1.0),
            w_neg=kwargs.get('w_neg', 1.0),
        )
    elif strategy_name == "combined":
        strategies = []
        for sub_strategy in kwargs.get('strategies', ['nearest_line', 'sampled_ray']):
            strategies.append(create_guidance_strategy(sub_strategy, **kwargs))
        return CombinedGuidance(
            strategies, 
            weights=kwargs.get('weights', None)
        )
    elif strategy_name.startswith("drag"):
        # Import drag guidance strategies
        from .drag_guidance import create_drag_guidance_strategy
        return create_drag_guidance_strategy(strategy_name, **kwargs)
    else:
        raise ValueError(f"Unknown guidance strategy: {strategy_name}")
