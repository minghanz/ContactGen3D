"""
Voxel operation utilities.

Contains functions for voxel coordinate transformations, ray casting, and voxel finding.
"""
import torch
import numpy as np
from typing import Tuple, List, Union, Optional


def world_to_voxel(
    world_coords: Union[np.ndarray, torch.Tensor],
    resolution: Union[int, Tuple[int, int, int]] = 64,
    bounds: Tuple[float, float] = (-0.5, 0.5)
) -> Union[np.ndarray, torch.Tensor]:
    """Convert world coordinates to voxel indices.

    Args:
        world_coords: [..., 3] world coordinates
        resolution: Voxel resolution (int or (D, H, W))
        bounds: (min, max) world bounds

    Returns:
        voxel_coords: [..., 3] voxel indices
    """
    is_torch = isinstance(world_coords, torch.Tensor)

    if isinstance(resolution, int):
        resolution = (resolution, resolution, resolution)

    min_bound, max_bound = bounds
    range_bound = max_bound - min_bound

    # Normalize to [0, 1]
    normalized = (world_coords - min_bound) / range_bound

    # Scale to resolution
    if is_torch:
        resolution_tensor = torch.tensor(resolution, device=world_coords.device, dtype=world_coords.dtype)
        voxel_coords = normalized * resolution_tensor
        # Clamp each dimension separately using scalar min/max
        # Assume cubic voxel grid (all dimensions same resolution)
        voxel_coords = torch.clamp(voxel_coords, 0.0, float(resolution[0] - 1)).long()
    else:
        voxel_coords = normalized * np.array(resolution)
        voxel_coords = np.clip(voxel_coords, 0, np.array(resolution) - 1).astype(np.int32)

    return voxel_coords


def voxel_to_world(
    voxel_coords: Union[np.ndarray, torch.Tensor],
    resolution: Union[int, Tuple[int, int, int]] = 64,
    bounds: Tuple[float, float] = (-0.5, 0.5)
) -> Union[np.ndarray, torch.Tensor]:
    """Convert voxel indices to world coordinates (center of voxel).

    Args:
        voxel_coords: [..., 3] voxel indices
        resolution: Voxel resolution (int or (D, H, W))
        bounds: (min, max) world bounds

    Returns:
        world_coords: [..., 3] world coordinates
    """
    is_torch = isinstance(voxel_coords, torch.Tensor)

    if isinstance(resolution, int):
        resolution = (resolution, resolution, resolution)

    min_bound, max_bound = bounds
    range_bound = max_bound - min_bound

    # Center of voxel
    if is_torch:
        resolution_tensor = torch.tensor(resolution, device=voxel_coords.device, dtype=torch.float32)
        normalized = (voxel_coords.float() + 0.5) / resolution_tensor
    else:
        normalized = (voxel_coords + 0.5) / np.array(resolution, dtype=np.float32)

    # Scale to world bounds
    world_coords = normalized * range_bound + min_bound

    return world_coords


def find_occupied_voxels(
    voxel_grid: torch.Tensor,
    threshold: float = 0.0
) -> torch.Tensor:
    """Find all occupied voxels in the grid.

    Args:
        voxel_grid: [B, 1, D, H, W] or [D, H, W] occupancy grid
        threshold: Occupancy threshold

    Returns:
        occupied_coords: [N, 3] voxel indices
    """
    # Handle batch dimension
    if voxel_grid.ndim == 5:
        # Take first batch
        voxel_grid = voxel_grid[0, 0]
    elif voxel_grid.ndim == 4:
        voxel_grid = voxel_grid[0]

    # Find occupied voxels
    occupied_mask = voxel_grid > threshold
    occupied_coords = torch.nonzero(occupied_mask, as_tuple=False)  # [N, 3]

    return occupied_coords


def sample_line_voxels(
    start_voxel: Union[np.ndarray, torch.Tensor],
    end_voxel: Union[np.ndarray, torch.Tensor]
) -> torch.Tensor:
    """Get all voxels along a line using 3D Bresenham algorithm.

    Args:
        start_voxel: [3] start voxel indices
        end_voxel: [3] end voxel indices

    Returns:
        line_voxels: [N, 3] voxel indices along the line
    """
    # Convert to numpy for Bresenham
    if isinstance(start_voxel, torch.Tensor):
        device = start_voxel.device
        start_np = start_voxel.cpu().numpy().astype(np.int32)
        end_np = end_voxel.cpu().numpy().astype(np.int32)
    else:
        device = None
        start_np = start_voxel.astype(np.int32)
        end_np = end_voxel.astype(np.int32)

    # 3D Bresenham
    line_coords = _bresenham_3d(tuple(start_np), tuple(end_np))

    # Convert to tensor
    line_voxels = torch.tensor(line_coords, dtype=torch.long)
    if device is not None:
        line_voxels = line_voxels.to(device)

    return line_voxels


def _bresenham_3d(start: Tuple[int, int, int], end: Tuple[int, int, int]) -> List[Tuple[int, int, int]]:
    """3D Bresenham line algorithm.

    Args:
        start: (x, y, z) start coordinates
        end: (x, y, z) end coordinates

    Returns:
        List of (x, y, z) coordinates along the line
    """
    x0, y0, z0 = start
    x1, y1, z1 = end

    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    dz = abs(z1 - z0)

    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    sz = 1 if z0 < z1 else -1

    result = []

    # Determine which axis has the longest distance
    if dx >= dy and dx >= dz:
        err_1 = dy - dx
        err_2 = dz - dx
        for i in range(dx + 1):
            result.append((x0, y0, z0))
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
            result.append((x0, y0, z0))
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
            result.append((x0, y0, z0))
            if err_1 > 0:
                y0 += sy
                err_1 -= dz
            if err_2 > 0:
                x0 += sx
                err_2 -= dz
            err_1 += dy
            err_2 += dx
            z0 += sz

    return result


def ray_cast_to_first_occupied(
    target_voxel: torch.Tensor,
    target_occupied: torch.Tensor,
    voxel_grid: torch.Tensor,
    all_voxels: bool = False
) -> torch.Tensor:
    """Cast ray from target to occupied voxel, return voxels along the way.

    Pure PyTorch implementation for better performance.

    Args:
        target_voxel: [3] starting voxel (torch.Tensor)
        target_occupied: [3] target occupied voxel (torch.Tensor)
        voxel_grid: [B, 1, D, H, W] or [D, H, W] occupancy grid (torch.Tensor)
        all_voxels: If True, return all voxels; if False, stop at first occupied

    Returns:
        ray_voxels: [N, 3] voxels along the ray (torch.Tensor)
    """
    device = voxel_grid.device

    # Handle batch dimension
    if voxel_grid.ndim == 5:
        voxel_grid = voxel_grid[0, 0]
    elif voxel_grid.ndim == 4:
        voxel_grid = voxel_grid[0]

    # Ensure inputs are on same device and proper dtype
    target_voxel = target_voxel.to(device=device, dtype=torch.float32)
    target_occupied = target_occupied.to(device=device, dtype=torch.float32)

    # Direction from target to occupied
    direction = target_occupied - target_voxel
    direction_norm = torch.norm(direction)

    if direction_norm < 1e-8:
        # Same voxel
        return target_voxel.long().unsqueeze(0)  # [1, 3]

    direction = direction / direction_norm
    max_distance = direction_norm + 1.0

    # Ray casting with vectorized approach
    step_size = 0.3
    num_steps = int(max_distance.item() / step_size) + 1

    # Generate ray positions: [num_steps, 3]
    t_values = torch.arange(0, num_steps, device=device, dtype=torch.float32) * step_size
    positions = target_voxel.unsqueeze(0) + t_values.unsqueeze(1) * direction.unsqueeze(0)

    # Convert to voxel indices
    voxel_positions = torch.round(positions).long()  # [num_steps, 3]

    # Filter out-of-bounds
    resolution = voxel_grid.shape[0]
    valid_mask = (
        (voxel_positions >= 0).all(dim=1) &
        (voxel_positions < resolution).all(dim=1)
    )
    valid_positions = voxel_positions[valid_mask]  # [num_valid, 3]

    if len(valid_positions) == 0:
        return target_voxel.long().unsqueeze(0)

    # Remove duplicates while preserving order
    # Use unique with return_inverse to maintain order
    unique_positions, inverse_indices = torch.unique(
        valid_positions, dim=0, return_inverse=True, sorted=False
    )

    # Return all unique positions (either all_voxels=True or no occupied found)
    if len(unique_positions) == 0:
        return target_voxel.long().unsqueeze(0)
    
    on_ray_unique = []
    # Get first occurrence of each unique position
    first_occurrence_mask = torch.zeros(len(unique_positions), dtype=torch.bool, device=device)
    for i in range(len(valid_positions)):
        idx = inverse_indices[i]
        if not first_occurrence_mask[idx]:
            first_occurrence_mask[idx] = True

            if all_voxels:
                on_ray_unique.append(valid_positions[i])
            else:
                # Check if occupied
                pos = valid_positions[i]
                if voxel_grid[pos[0], pos[1], pos[2]] > 0:
                    break
                else:
                    on_ray_unique.append(pos)

    return torch.stack(on_ray_unique) if on_ray_unique else target_voxel.long().unsqueeze(0)
