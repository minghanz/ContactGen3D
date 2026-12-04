"""
Voxel Visualization System for Amodal3R

This module provides a separate visualization system for voxel guidance data,
allowing for saving/loading voxel data and flexible rendering options.
"""

import os
import pickle
import json
from typing import List, Dict, Optional, Any, Union
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mpl_toolkits.mplot3d import Axes3D

from PIL import Image
from amodal3r.utils import wandb_stub as wandb


import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from pathlib import Path


class VoxelVisualizationData:
    """Container for voxel visualization data with save/load functionality."""
    
    def __init__(self, voxel_grids: List[Dict], timesteps: List[float], 
                 metadata: Optional[Dict] = None):
        """Initialize voxel visualization data.
        
        Args:
            voxel_grids: List of voxels_dict for each timestep
            timesteps: List of timestep values  
            metadata: Optional metadata about the experiment
        """
        self.voxel_grids = voxel_grids
        self.timesteps = timesteps
        self.metadata = metadata or {}
        
    def save(self, filepath: Union[str, Path]) -> None:
        """Save visualization data to disk."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Create data structure for saving
        save_data = {
            'voxel_grids': self.voxel_grids,
            'timesteps': self.timesteps,
            'metadata': self.metadata,
            'version': '1.0'  # For future compatibility
        }
        
        # Save as pickle for numpy arrays and complex data
        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'VoxelVisualizationData':
        """Load visualization data from disk."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Visualization data file not found: {filepath}")
            
        with open(filepath, 'rb') as f:
            save_data = pickle.load(f)
        
        return cls(
            voxel_grids=save_data['voxel_grids'],
            timesteps=save_data['timesteps'],
            metadata=save_data.get('metadata', {})
        )
    
    def export_metadata(self, filepath: Union[str, Path]) -> None:
        """Export metadata as JSON for easy inspection."""
        filepath = Path(filepath)
        metadata_json = {
            'timesteps': self.timesteps,
            'num_steps': len(self.voxel_grids),
            'metadata': self.metadata
        }
        
        # Add summary info about voxel_grids
        if self.voxel_grids:
            first_grid = self.voxel_grids[0]
            metadata_json['voxel_keys'] = list(first_grid.keys()) if isinstance(first_grid, dict) else []
        
        with open(filepath, 'w') as f:
            json.dump(metadata_json, f, indent=2)


class VoxelVisualizer:
    """Voxel visualization system with flexible rendering and logging options."""
    
    def __init__(self):
        pass
    
    def _calculate_optimal_azimuth(self, target_points: np.ndarray) -> float:
        """Calculate optimal viewing azimuth to maximize visibility of lines from origin to target points.
        
        Args:
            target_points: Array of shape (N, 3) containing target point coordinates
            
        Returns:
            Optimal azimuth angle in degrees
        """
        if target_points.shape[0] == 0:
            return -90  # Default azimuth
        
        # Extract x,y coordinates (ignore z for azimuth calculation)
        xy_points = target_points[:, :2]  # Shape: (N, 2)
        
        if target_points.shape[0] == 1:
            # Single point: view perpendicular to the line from origin to point
            azim_rad = np.arctan2(xy_points[0, 1], xy_points[0, 0])
            azim_deg = (azim_rad * 180 / np.pi) - 90
            
            # Normalize azimuth to range [-135°, 45°] to disambiguate the two possible directions
            while azim_deg > 45:
                azim_deg -= 180
            while azim_deg <= -135:
                azim_deg += 180
                
            return azim_deg
        
        # Multiple points: find the direction that maximizes visibility of all lines
        # We want to view perpendicular to the principal direction of the point spread
        
        # Method 1: Use PCA to find principal direction
        # Center the points (though they should already be relative to origin)
        centered_points = xy_points - np.mean(xy_points, axis=0)
        
        # Handle edge case where all points are at origin
        if np.allclose(centered_points, 0, atol=1e-6):
            return -90
        
        # Compute covariance matrix
        cov_matrix = np.cov(centered_points.T)
        
        # Get principal component (eigenvector with largest eigenvalue)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        principal_direction = eigenvectors[:, -1]  # Last column is eigenvector of largest eigenvalue
        
        # The optimal viewing direction is perpendicular to the principal direction
        # If principal direction is [px, py], one perpendicular direction is [-py, px]
        optimal_dir = np.array([-principal_direction[1], principal_direction[0]])
        
        # Convert to azimuth angle
        azim_rad = np.arctan2(optimal_dir[1], optimal_dir[0])
        azim_deg = azim_rad * 180 / np.pi
        
        # Normalize azimuth to range [-135°, 45°] to disambiguate the two possible directions
        while azim_deg > 45:
            azim_deg -= 180
        while azim_deg <= -135:
            azim_deg += 180
            
        return azim_deg
    
    def create_visualization_data(self, voxel_grids: List[Dict], timesteps: List[float],
                                  metadata: Optional[Dict] = None) -> VoxelVisualizationData:
        """Create a VoxelVisualizationData object."""
        return VoxelVisualizationData(voxel_grids, timesteps, metadata)
    
    def save_voxel_data(self, voxel_grids: List[Dict], timesteps: List[float],
                        save_path: Union[str, Path], metadata: Optional[Dict] = None) -> Path:
        """Save voxel data to disk for later rendering.
        
        Args:
            voxel_grids: List of voxels_dict for each timestep
            timesteps: List of timestep values
            save_path: Path to save the data
            metadata: Optional metadata about the experiment
        
        Returns:
            Path to saved data file
        """
        save_path = Path(save_path)
        if save_path.suffix != '.pkl':
            save_path = save_path.with_suffix('.pkl')
        
        viz_data = self.create_visualization_data(voxel_grids, timesteps, metadata)
        viz_data.save(save_path)
        
        # Also save metadata as JSON for easy inspection
        metadata_path = save_path.with_suffix('.json')
        viz_data.export_metadata(metadata_path)
        
        print(f"Voxel data saved to: {save_path}")
        print(f"Metadata saved to: {metadata_path}")
        
        return save_path
    
    def load_voxel_data(self, load_path: Union[str, Path]) -> VoxelVisualizationData:
        """Load previously saved voxel data."""
        load_path = Path(load_path)
        if load_path.suffix != '.pkl':
            load_path = load_path.with_suffix('.pkl')
            
        return VoxelVisualizationData.load(load_path)
    
    def _get_vis_keys_for_strategy(self, strategy_name: Optional[str], 
                                   guidance_mode: str) -> List[List[str]]:
        """Get visualization keys based on guidance strategy and mode (matches flow_euler.py logic)."""
        # Match the original logic exactly
        if guidance_mode == 'none':
            return [['occupied_pred_voxels'], ['slice_pred_voxels_z0']]
        elif 'translation' in guidance_mode:
            return [['occupied_pred_voxels']]
        elif strategy_name:  # hasattr(self.guidance_strategy, 'name') equivalent
            if strategy_name == "sampled_ray":
                return [
                    ['guidance_voxels', 'occupied_guided_voxels'], 
                    ['guidance_voxels', 'occupied_pred_voxels'], 
                    ['guidance_voxels'], 
                    ['opposite_guidance_voxels'], 
                    ['slice_pred_voxels_z0'], 
                    ['slice_guided_voxels_z0']
                ]
            elif strategy_name == "combined":
                return [
                    ['guidance_voxels', 'nearest_line_voxels', 'sampled_ray_voxels'], 
                    ['guidance_voxels', 'occupied_pred_voxels'], 
                    ['guidance_voxels'], 
                    ['opposite_guidance_voxels']
                ]
            elif strategy_name == "drag":
                return [
                    # ['occupied_guided_voxels', 'content_target_voxels', 'edit_target_voxels'],
                    ['occupied_guided_voxels', 'occ_penalty_voxels', 'edit_target_voxels'],
                    # ['occupied_pred_voxels', 'content_source_voxels', 'edit_source_voxels'],
                    ['occupied_pred_voxels', 'edit_source_voxels'],
                    # ['content_target_voxels', 'edit_target_voxels'],
                    ['edit_target_voxels'],
                    # ['content_source_voxels', 'edit_source_voxels'],
                    ['edit_source_voxels'],
                    ['slice_pred_voxels_z0'], 
                    ['slice_guided_voxels_z0']
                ]
            else:  # NearestVoxelLine or others
                return [
                    ['guidance_voxels', 'occupied_guided_voxels'], 
                    ['guidance_voxels', 'occupied_pred_voxels'], 
                    ['guidance_voxels'], 
                    ['opposite_guidance_voxels'], 
                    ['slice_pred_voxels_z0'], 
                    ['slice_guided_voxels_z0']
                ]
        else:
            return [['occupied_pred_voxels']]
        
    def visualize_single_step(self, voxels_dict: Dict, step_idx: int, t: float, 
                              save_dir: Optional[Path] = None,
                              vis_keys: List[str] = ['guidance_voxels']) -> Optional[plt.Figure]:
        """Visualize voxels for a single denoising step.
        
        Args:
            voxels_dict: Voxel data for this step
            step_idx: Step index for naming
            t: Timestep value
            save_dir: Directory to save PNG files (optional)
            vis_keys: Keys to visualize
        
        Returns:
            matplotlib Figure object
        """

        cmaps = {
            'guidance_voxels': 'Reds',
            'opposite_guidance_voxels': 'Oranges', 
            'occupied_guided_voxels': 'Blues',
            'occupied_pred_voxels': 'Blues',
            'NearestVoxelLine_voxels': 'Greens',
            'SampledRay_voxels': 'Purples'
        }
        
        name_from_keys = '-'.join(vis_keys)
        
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
                    cbar = plt.colorbar(sc_plot, ax=ax, shrink=0.6, aspect=20)
        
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
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f'voxels_{name_from_keys}_step_{step_idx:03d}_t_{t:.2f}.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
        return fig
    
    def visualize_single_slice(self, voxels_dict: Dict, step_idx: int, t: float,
                               save_dir: Optional[Path] = None,
                               vis_key: str = 'slice_pred_voxels_z0') -> Optional[plt.Figure]:
        """Visualize a single voxel slice at a specific timestep.
        
        Args:
            voxels_dict: Voxel data for this step
            step_idx: Step index for naming
            t: Timestep value
            save_dir: Directory to save PNG files (optional)
            vis_key: Key for slice data to visualize
        
        Returns:
            matplotlib Figure object
        """

        # Create a figure for the slice visualization
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))

        if vis_key in voxels_dict and len(voxels_dict[vis_key]) > 0:
            slice_data = voxels_dict[vis_key]
            if len(slice_data) > 0:
                # Flip the y-axis to show y from bottom to top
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
                ax.set_xlim(-0.5, slice_data[0].shape[1]-0.5)
                ax.set_ylim(-0.5, slice_data[0].shape[0]-0.5)
                # Set tick labels to range from -0.5 to 0.5
                x_ticks = np.linspace(-0.5, slice_data[0].shape[1]-0.5, 11)
                y_ticks = np.linspace(-0.5, slice_data[0].shape[0]-0.5, 11)
                x_labels = np.linspace(-0.5, 0.5, 11)
                y_labels = np.linspace(-0.5, 0.5, 11)
                ax.set_xticks(x_ticks)
                ax.set_yticks(y_ticks)
                ax.set_xticklabels([f'{x:.1f}' for x in x_labels])
                ax.set_yticklabels([f'{y:.1f}' for y in y_labels])
                ax.axis('on')

        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f'voxels_{vis_key}_step_{step_idx:03d}_t_{t:.2f}.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')

        return fig
    
    def visualize_single_step_plotly(self, voxels_dict: Dict, step_idx: int, t: float,
                                     vis_keys: List[str] = ['guidance_voxels'],
                                     save_dir: Optional[Path] = None) -> Optional[go.Figure]:
        """Create interactive Plotly 3D scatter plot for a single step.
        
        Args:
            voxels_dict: Voxel data for this step
            step_idx: Step index for naming
            t: Timestep value
            vis_keys: Keys to visualize
            save_dir: Optional directory to save files
            
        Returns:
            Plotly Figure object
        """
        
        # Colorscale mapping for different voxel types (matching matplotlib cmaps)
        colorscale_map = {
            'guidance_voxels': 'Reds',
            'opposite_guidance_voxels': 'Oranges',
            'occupied_guided_voxels': 'Blues',
            'occupied_pred_voxels': 'Blues',
            'NearestVoxelLine_voxels': 'Greens',
            'SampledRay_voxels': 'Purples'
        }
        
        fig = go.Figure()
        
        # Add scatter plots for each voxel type
        for key in vis_keys:
            key_world = f'{key}_world'
            key_occ = f'{key}_occ'
            
            if key_world in voxels_dict and len(voxels_dict[key_world]) > 0:
                coords = voxels_dict[key_world][0]  # First batch
                occ = voxels_dict[key_occ][0]
                
                if len(coords) > 0:
                    # Use raw occupancy values for color mapping (like matplotlib does)
                    color_values = occ
                    
                    fig.add_trace(go.Scatter3d(
                        x=coords[:, 0],
                        y=coords[:, 1], 
                        z=coords[:, 2],
                        mode='markers',
                        marker=dict(
                            size=4,
                            color=color_values,
                            colorscale=colorscale_map.get(key, 'Viridis'),
                            opacity=0.7,
                            showscale=True,
                            colorbar=dict(
                                # title=f'{key}',
                                x=1.02 + 0.15 * vis_keys.index(key),
                                len=0.8
                            ),
                            cmin=np.min(color_values) if len(color_values) > 1 else color_values[0] - 1,
                            cmax=np.max(color_values) if len(color_values) > 1 else color_values[0] + 1
                        ),
                        name=key,
                        hovertemplate=f'<b>{key}</b><br>' +
                                     'X: %{x:.3f}<br>' +
                                     'Y: %{y:.3f}<br>' +
                                     'Z: %{z:.3f}<br>' +
                                     'Occupancy: %{marker.color:.3f}<br>' +
                                     '<extra></extra>'
                    ))
        
        # Add target point if available
        if 'target_point' in voxels_dict:
            target_point = voxels_dict['target_point']
            if target_point is not None:
                if target_point.ndim == 1:
                    target_point = target_point.reshape(1, -1)
                
                fig.add_trace(go.Scatter3d(
                    x=target_point[:, 0],
                    y=target_point[:, 1],
                    z=target_point[:, 2],
                    mode='markers',
                    marker=dict(
                        size=10,
                        color='black',
                        symbol='diamond',
                    ),
                    name='Target Point',
                    hovertemplate='<b>Target Point</b><br>' +
                                 'X: %{x:.3f}<br>' +
                                 'Y: %{y:.3f}<br>' +
                                 'Z: %{z:.3f}<br>' +
                                 '<extra></extra>'
                ))
        
        # Update layout for better 3D visualization
        fig.update_layout(
            title=f'Interactive Voxels at t={t:.2f} (Step {step_idx})',
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                xaxis=dict(range=[-0.5, 0.5]),
                yaxis=dict(range=[-0.5, 0.5]),
                zaxis=dict(range=[-0.5, 0.5]),
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                ),
                aspectmode='cube'
            ),
            showlegend=True,
            width=800,
            height=600,
            margin=dict(l=0, r=0, b=0, t=50)
        )
        
        # Save HTML and PNG files if requested
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate filename using same pattern as matplotlib version
            name_from_keys = '-'.join(vis_keys)
            base_name = f'voxels_{name_from_keys}_step_{step_idx:03d}_t_{t:.2f}'
            
            # Save as HTML for interactivity
            html_path = save_dir / f'{base_name}.html'
            fig.write_html(str(html_path))
            print(f"   💾 Saved interactive plot: {html_path}")
            
            # Also save as PNG for static use (GIFs, etc.)
            try:
                png_path = save_dir / f'{base_name}.png'
                fig.write_image(str(png_path), width=800, height=600, scale=2)
                print(f"   💾 Saved static PNG: {png_path}")
            except Exception as e:
                print(f"   ⚠️  Could not save PNG (install kaleido: pip install kaleido): {e}")
        
        return fig
    
    def visualize_slice_plotly(self, voxels_dict: Dict, step_idx: int, t: float,
                               vis_key: str = 'slice_pred_voxels_z0',
                               save_dir: Optional[Path] = None) -> Optional[go.Figure]:
        """Create interactive Plotly heatmap for voxel slice.
        
        Args:
            voxels_dict: Voxel data for this step
            step_idx: Step index for naming
            t: Timestep value
            vis_key: Key for slice data
            save_dir: Optional directory to save files
            
        Returns:
            Plotly Figure object
        """
        
        if vis_key not in voxels_dict or len(voxels_dict[vis_key]) == 0:
            print(f"No data found for key: {vis_key}")
            return None
        
        slice_data = voxels_dict[vis_key][0]  # First batch
        
        # Create interactive heatmap
        fig = go.Figure(data=go.Heatmap(
            z=slice_data.T,  # Transpose for correct orientation
            colorscale='Viridis',
            showscale=True,
            hovertemplate='X: %{x}<br>Y: %{y}<br>Value: %{z:.3f}<extra></extra>'
        ))
        
        # Update layout
        fig.update_layout(
            title=f'Interactive {vis_key} at t={t:.2f} (Step {step_idx})',
            xaxis_title='X (voxels)',
            yaxis_title='Y (voxels)',
            width=600,
            height=600,
            margin=dict(l=50, r=50, b=50, t=50)
        )
        
        # Save HTML and PNG files if requested
        if save_dir:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate filename using same pattern as matplotlib version
            base_name = f'voxels_{vis_key}_step_{step_idx:03d}_t_{t:.2f}'
            
            # Save as HTML for interactivity
            html_path = save_dir / f'{base_name}.html'
            fig.write_html(str(html_path))
            print(f"   💾 Saved interactive slice plot: {html_path}")
            
            # Also save as PNG for static use (GIFs, etc.)
            try:
                png_path = save_dir / f'{base_name}.png'
                fig.write_image(str(png_path), width=600, height=600, scale=2)
                print(f"   💾 Saved static PNG: {png_path}")
            except Exception as e:
                print(f"   ⚠️  Could not save PNG (install kaleido: pip install kaleido): {e}")
        
        return fig
    
    def create_progression_visualization(self, voxel_grids: List[Dict], timesteps: List[float],
                                       save_path: Optional[Union[str, Path]] = None,
                                       file_vis_fmt: str = 'png',  # 'png', 'html'
                                       wandb_vis_fmt: str = 'png',
                                       log_params: Optional[Dict] = None,
                                       guidance_strategy_name: Optional[str] = None,
                                       guidance_mode: str = 'post_dn',) -> Dict[str, Any]:
        """Create progression visualization from voxel grids.
        
        Args:
            voxel_grids: List of voxels_dict for each timestep
            timesteps: List of timestep values
            save_path: Path to save outputs (without extension)
            file_vis_fmt: Output file_vis_fmt ('png', 'html') - html only valid with wandb_vis_fmt='html'
            log_params: Parameters for logging
            guidance_strategy_name: Name of guidance strategy for determining vis keys
            guidance_mode: Guidance file_vis_fmt for determining vis keys
            wandb_vis_fmt: 'png' for static images, 'html' for Plotly plots
        
        Returns:
            Dict with paths and results
        """
        
        log_params = log_params or {}
        obj_name = log_params.get('obj_name', 'experiment')
        results = {}
        
        # Determine visualization keys based on guidance strategy
        vis_keys_list = self._get_vis_keys_for_strategy(guidance_strategy_name, guidance_mode)
        
        for vis_keys in vis_keys_list:
            name_from_keys = '-'.join(vis_keys)
            print(f"Creating progression for keys: {vis_keys}")
            
            # Check if this is a slice visualization
            is_slice = name_from_keys in ['slice_pred_voxels_z0', 'slice_guided_voxels_z0']
            value = 'occ'

            if wandb_vis_fmt == 'html' or (wandb_vis_fmt == 'none' and file_vis_fmt == 'html'):

                if ('edit' in name_from_keys or 'content' in name_from_keys) and 'occupied' not in name_from_keys:
                    value = 'dweight'
                    # Apply the same visualization logic for both occupancy and density weight
                    name_from_keys = name_from_keys + f"_{value}"
                elif not is_slice:
                    # Apply the same visualization logic for both occupancy and density weight
                    name_from_keys = name_from_keys + f"_{value}"

                # Use Plotly for html visualizations
                combined_fig = self._create_combined_plotly_figure(
                    voxel_grids, timesteps, vis_keys, name_from_keys, is_slice, value=value
                )
                if combined_fig:
                    if wandb_vis_fmt == 'html':
                        # Log to wandb
                        wandb.log({f'{name_from_keys}/{obj_name}': wandb.Plotly(combined_fig)}, step=0)

                    # Save to disk based on file_vis_fmt
                    if save_path:
                        save_path_obj = Path(save_path)
                        save_path_obj.parent.mkdir(parents=True, exist_ok=True)
                        
                        if file_vis_fmt == 'html':
                            html_path = save_path_obj.with_name(f"{save_path_obj.name}_{name_from_keys}.html")
                            combined_fig.write_html(str(html_path))
                            print(f"   💾 Saved combined interactive HTML: {html_path}")
                        elif file_vis_fmt == 'png':
                            png_path = save_path_obj.with_name(f"{save_path_obj.name}_{name_from_keys}.png")
                            combined_fig.write_image(str(png_path), width=800, height=600, scale=2)
                            print(f"   💾 Saved combined PNG from Plotly: {png_path}")
            
            elif wandb_vis_fmt == 'png' or (wandb_vis_fmt == 'none' and file_vis_fmt == 'png'):
                
                if ('edit' in name_from_keys or 'content' in name_from_keys) and 'occupied' not in name_from_keys:
                    value = 'dweight'
                    # Apply the same visualization logic for both occupancy and density weight
                    name_from_keys = name_from_keys + f"_{value}"
                elif not is_slice:
                    # Apply the same visualization logic for both occupancy and density weight
                    name_from_keys = name_from_keys + f"_{value}"

                # Use matplotlib for PNG visualizations
                combined_fig = self._create_combined_matplotlib_figure(
                    voxel_grids, timesteps, vis_keys, name_from_keys, is_slice, value=value
                )
                if combined_fig:
                    # plt.show()
                    # Log to wandb
                    if wandb_vis_fmt == 'png':
                        wandb.log({f'{name_from_keys}/{obj_name}': wandb.Image(combined_fig)}, step=0)
                        print(f"   📊 Logged to wandb: {name_from_keys}/{obj_name}")

                    # Save PNG file if save_path provided
                    if save_path:
                        save_path_obj = Path(save_path)
                        save_path_obj.parent.mkdir(parents=True, exist_ok=True)

                        if file_vis_fmt == 'png':
                            png_path = save_path_obj.with_name(f"{save_path_obj.name}_{name_from_keys}.png")
                            combined_fig.savefig(png_path, dpi=150, bbox_inches='tight')
                            print(f"   💾 Saved combined matplotlib PNG: {png_path}")
                    
                    # Close the figure
                    plt.close(combined_fig)
        
        return results
    
    def _create_combined_matplotlib_figure(self, voxel_grids: List[Dict], timesteps: List[float],
                                         vis_keys: List[str], name_from_keys: str, is_slice: bool,
                                         value='occ') -> Optional[plt.Figure]:
        """Create a single combined matplotlib figure with subplots for all timesteps."""
        num_steps = len(voxel_grids)
        if num_steps == 0:
            return None
        
        # Calculate subplot grid dimensions
        cols = min(4, num_steps)  # Max 4 columns
        rows = (num_steps + cols - 1) // cols  # Ceiling division
        
        # Create figure with different approaches for 2D vs 3D
        fig_width = 4 * cols
        fig_height = 4 * rows
        fig = plt.figure(figsize=(fig_width, fig_height))
        
        if is_slice:
            # For slice visualization, use regular subplots
            axes = fig.subplots(rows, cols)
            # Handle single subplot case
            if num_steps == 1:
                axes = np.array([axes])
            elif rows == 1:
                axes = axes.reshape(1, -1)
            elif cols == 1:
                axes = axes.reshape(-1, 1)
        else:
            # For 3D scatter, we'll create axes manually to avoid 2D/3D conflicts
            axes = np.empty((rows, cols), dtype=object)
        
        # Color maps for different voxel types
        cmaps = {
            'guidance_voxels': 'Reds',
            'opposite_guidance_voxels': 'Oranges', 
            'occupied_guided_voxels': 'Blues',
            'occupied_pred_voxels': 'Blues',
            'NearestVoxelLine_voxels': 'Greens',
            'SampledRay_voxels': 'Purples',
            'edit_target_voxels': 'Reds',
            'edit_source_voxels': 'Reds',
            'content_target_voxels': 'Greens',
            'content_source_voxels': 'Greens',
            'occ_penalty_voxels': 'Greens',
        }
        
        # Calculate global min/max values for consistent color scaling
        if is_slice:
            # For slice data, find global min/max across all timesteps
            all_slice_values = []
            for voxel_grid in voxel_grids:
                if name_from_keys in voxel_grid and len(voxel_grid[name_from_keys]) > 0:
                    slice_data = voxel_grid[name_from_keys][0]
                    all_slice_values.extend(slice_data.flatten())
            
            if all_slice_values:
                vmin, vmax = np.min(all_slice_values), np.max(all_slice_values)
            else:
                vmin, vmax = 0, 1
        else:
            # For scatter data, find global min/max for each voxel type
            voxel_type_ranges = {}
            for key in vis_keys:
                key_occ = f'{key}_{value}'
                all_occ_values = []
                for voxel_grid in voxel_grids:
                    if key_occ in voxel_grid and len(voxel_grid[key_occ]) > 0:
                        occ = voxel_grid[key_occ][0]
                        if len(occ) > 0:
                            all_occ_values.extend(occ)
                
                if all_occ_values:
                    voxel_type_ranges[key] = (np.min(all_occ_values), np.max(all_occ_values))
                else:
                    voxel_type_ranges[key] = (0, 1)
        
        # Store plot objects for global colorbar
        im_plots = []
        scatter_plots = {}
        
        for i, (voxel_grid, t) in enumerate(zip(voxel_grids, timesteps)):
            row = i // cols
            col = i % cols
            
            if is_slice:
                ax = axes[row, col] if rows > 1 else axes[col]
                # Handle slice visualization with consistent colormap
                if name_from_keys in voxel_grid and len(voxel_grid[name_from_keys]) > 0:
                    slice_data = voxel_grid[name_from_keys][0]  # First batch
                    
                    # Use consistent colormap and scaling across all subplots
                    im_plot = ax.imshow(slice_data.T, cmap='viridis', interpolation='nearest', 
                                      origin='lower', vmin=vmin, vmax=vmax)
                    
                    # Store the first plot for global colorbar
                    if i == 0:
                        im_plots.append(im_plot)
                    
                    ax.set_title(f't={t:.2f}')
                    ax.set_xlabel('X (nx)')
                    ax.set_ylabel('Y (ny)')
                    
                    # Set axis limits and tick labels
                    ax.set_xlim(-0.5, slice_data.shape[1]-0.5)
                    ax.set_ylim(-0.5, slice_data.shape[0]-0.5)
                    
                    x_ticks = np.linspace(-0.5, slice_data.shape[1]-0.5, 6)  # Fewer ticks for subplots
                    y_ticks = np.linspace(-0.5, slice_data.shape[0]-0.5, 6)
                    x_labels = np.linspace(-0.5, 0.5, 6)
                    y_labels = np.linspace(-0.5, 0.5, 6)
                    ax.set_xticks(x_ticks)
                    ax.set_yticks(y_ticks)
                    ax.set_xticklabels([f'{x:.1f}' for x in x_labels])
                    ax.set_yticklabels([f'{y:.1f}' for y in y_labels])
                else:
                    ax.set_title(f't={t:.2f} (No data)')
                    ax.axis('off')
            else:
                # Handle 3D scatter visualization - create 3D axes directly
                # Create 3D subplot directly without conflicts
                ax = fig.add_subplot(rows, cols, i+1, projection='3d')
                axes[row, col] = ax  # Store for later reference
                
                for key in vis_keys:
                    key_world = f'{key}_{"world" if value == "occ" else "guide"}'
                    key_occ = f'{key}_{value}'
                    
                    if key_world in voxel_grid and len(voxel_grid[key_world]) > 0:
                        coords = voxel_grid[key_world][0]  # First batch
                        try:
                            occ = voxel_grid[key_occ][0]
                        except KeyError as e:
                            print(f"Warning: missing voxel data {e}, skipping {key}.")
                            continue
                        if len(coords) > 0:
                            # Use consistent colormap and scaling
                            cmap = cmaps.get(key, 'viridis')
                            vmin_key, vmax_key = voxel_type_ranges[key]
                            sc_plot = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], 
                                        c=occ, cmap=cmap, s=15, alpha=0.7,  # Smaller points for subplots
                                        vmin=vmin_key, vmax=vmax_key,
                                        label=f'{key}' if i == 0 else "")  # Only label first subplot
                            
                            # Store the first scatter plot for each voxel type for global colorbar
                            if key not in scatter_plots:
                                scatter_plots[key] = sc_plot
                
                # Add target point
                view_azim = -90
                if 'target_point' in voxel_grid:
                    target_point = voxel_grid['target_point']
                    ax.scatter(target_point[:, 0], target_point[:, 1], target_point[:, 2], 
                                c='black', s=100, marker='*', 
                                label='Target Point' if i == 0 else "")
                    # Decide viewing direction (azim) based on target point position
                    view_azim = self._calculate_optimal_azimuth(target_point)

                ax.set_xlabel('X')
                ax.set_ylabel('Y') 
                ax.set_zlabel('Z')
                ax.set_xlim(-0.5, 0.5)
                ax.set_ylim(-0.5, 0.5)
                ax.set_zlim(-0.5, 0.5)
                ax.view_init(elev=20, azim=view_azim)
                ax.set_title(f't={t:.2f}')
        
        # Hide unused subplots
        for i in range(num_steps, rows * cols):
            row = i // cols
            col = i % cols
            if is_slice:
                ax = axes[row, col] if rows > 1 else axes[col]
                ax.axis('off')
            # For 3D plots, unused slots are already empty in the axes array
        
        # Add global legend for scatter plots
        if not is_slice and scatter_plots:
            # Collect unique labels from all scatter plots
            legend_elements = []
            for key in vis_keys:
                if key in scatter_plots:
                    # Create legend entry using the color from the scatter plot
                    cmap = cmaps.get(key, 'viridis')
                    # Use a representative color from the colormap
                    colormap = cm.get_cmap(cmap)
                    legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                                    markerfacecolor=colormap(0.5), markersize=8, 
                                                    label=key, alpha=0.7))
            
            # Add target point to legend if it exists
            if any('target_point' in vg for vg in voxel_grids):
                legend_elements.append(plt.Line2D([0], [0], marker='*', color='black', 
                                                linestyle='None', markersize=10, 
                                                label='Target Point'))
            
            # Add legend to the figure
            fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.9, 0.95), 
                      ncol=min(len(legend_elements), 4), frameon=True, fancybox=True, shadow=True)
        
        # Add global colorbar
        if is_slice and im_plots:
            # Create global colorbar for slice visualization with better positioning
            # Create a dedicated axes for the colorbar
            cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
            cbar = fig.colorbar(im_plots[0], cax=cbar_ax)
            cbar.set_label('Slice Value', rotation=270, labelpad=15)
        elif not is_slice and scatter_plots:
            # Create global colorbars for scatter plots (one per voxel type)
            # Position them side by side on the right
            colorbar_width = 0.01
            colorbar_spacing = 0.06
            start_x = 0.9
            
            for idx, (key, sc_plot) in enumerate(scatter_plots.items()):
                cbar_ax = fig.add_axes([start_x + idx * colorbar_spacing, 0.15, colorbar_width, 0.7])
                cbar = fig.colorbar(sc_plot, cax=cbar_ax)
                cbar.set_label(f'{key}', rotation=270, labelpad=12)
        
        # Adjust layout and add overall title
        fig.suptitle(f'Combined Voxels - {name_from_keys}', fontsize=16)
        
        # Adjust layout to make room for colorbars and legend
        if is_slice:
            # Make room for dedicated colorbar on the right
            plt.tight_layout(rect=[0, 0, 0.9, 0.96])  # Make room for colorbar and title
        else:
            # Make more room for multiple colorbars in scatter plots and global legend
            num_colorbars = len(scatter_plots) if scatter_plots else 0
            right_margin = max(0.85, 1.0 - num_colorbars * 0.05)
            # Leave more space at top for legend
            top_margin = 0.94 if scatter_plots else 0.96
            plt.tight_layout(rect=[0, 0, right_margin, top_margin])
        
        return fig
    
    def _create_combined_plotly_figure(self, voxel_grids: List[Dict], timesteps: List[float],
                                     vis_keys: List[str], name_from_keys: str, is_slice: bool, 
                                     value: str = 'occ') -> Optional[go.Figure]:
        """Create a single combined Plotly figure with subplots for all timesteps."""
        num_steps = len(voxel_grids)
        if num_steps == 0:
            return None
        
        # Calculate subplot grid dimensions
        cols = min(4, num_steps)  # Max 4 columns
        rows = (num_steps + cols - 1) // cols  # Ceiling division
        
        if is_slice:
            # Create subplots for heatmaps
            fig = make_subplots(
                rows=rows, cols=cols,
                subplot_titles=[f't={t:.2f}' for t in timesteps],
                vertical_spacing=0.1,
                horizontal_spacing=0.1
            )
            
            for i, (voxel_grid, t) in enumerate(zip(voxel_grids, timesteps)):
                row = i // cols + 1
                col = i % cols + 1
                
                if name_from_keys in voxel_grid and len(voxel_grid[name_from_keys]) > 0:
                    slice_data = voxel_grid[name_from_keys][0]  # First batch
                    
                    fig.add_trace(
                        go.Heatmap(
                            z=slice_data.T,  # Transpose for correct orientation
                            colorscale='Viridis',
                            showscale=(i == 0),  # Only show colorbar for first subplot
                            hovertemplate=f't={t:.2f}<br>X: %{{x}}<br>Y: %{{y}}<br>Value: %{{z:.3f}}<extra></extra>'
                        ),
                        row=row, col=col
                    )
        else:
            # Create 3D subplots for scatter plots
            # Use specs to define 3D subplot types
            subplot_specs = []
            subplot_titles = []
            for i in range(num_steps):
                subplot_titles.append(f't={timesteps[i]:.2f}')
            
            # Create subplot specifications for 3D plots
            specs = []
            for row_idx in range(rows):
                row_specs = []
                for col_idx in range(cols):
                    step_idx = row_idx * cols + col_idx
                    if step_idx < num_steps:
                        row_specs.append({"type": "scene"})
                    else:
                        row_specs.append(None)
                specs.append(row_specs)
            
            fig = make_subplots(
                rows=rows, cols=cols,
                specs=specs,
                subplot_titles=subplot_titles,
                vertical_spacing=0.05,
                horizontal_spacing=0.05
            )
            
            # Colorscale mapping for different voxel types
            colorscale_map = {
                'guidance_voxels': 'Reds',
                'opposite_guidance_voxels': 'Oranges',
                'occupied_guided_voxels': 'Blues',
                'occupied_pred_voxels': 'Blues',
                'NearestVoxelLine_voxels': 'Greens',
                'SampledRay_voxels': 'Purples',
                'edit_target_voxels': 'Reds',
                'edit_source_voxels': 'Reds',
                'content_target_voxels': 'Greens',
                'content_source_voxels': 'Greens',
                'occ_penalty_voxels': 'Greens',
            }
            
            # Calculate global min/max for each voxel type across all timesteps
            voxel_type_ranges = {}
            for key in vis_keys:
                key_occ = f'{key}_{value}'
                all_occ_values = []
                for voxel_grid in voxel_grids:
                    if key_occ in voxel_grid and len(voxel_grid[key_occ]) > 0:
                        occ = voxel_grid[key_occ][0]
                        if len(occ) > 0:
                            all_occ_values.extend(occ)
                
                if all_occ_values:
                    voxel_type_ranges[key] = (np.min(all_occ_values), np.max(all_occ_values))
                else:
                    voxel_type_ranges[key] = (0, 1)
            
            # Add traces for each timestep
            for i, (voxel_grid, t) in enumerate(zip(voxel_grids, timesteps)):
                row = i // cols + 1
                col = i % cols + 1
                
                for key in vis_keys:
                    key_world = f'{key}_{"world" if value == "occ" else "guide"}'
                    key_occ = f'{key}_{value}'
                    
                    if key_world in voxel_grid and len(voxel_grid[key_world]) > 0:
                        coords = voxel_grid[key_world][0]  # First batch
                        occ = voxel_grid[key_occ][0]
                        
                        if len(coords) > 0:
                            # Show colorbar only once per voxel type (first occurrence)
                            show_colorbar = (i == 0)
                            cmin, cmax = voxel_type_ranges[key]
                            
                            fig.add_trace(go.Scatter3d(
                                x=coords[:, 0],
                                y=coords[:, 1],
                                z=coords[:, 2],
                                mode='markers',
                                marker=dict(
                                    size=4,
                                    color=occ,
                                    colorscale=colorscale_map.get(key, 'Viridis'),
                                    opacity=0.7,
                                    showscale=show_colorbar,
                                    colorbar=dict(
                                        x=1.02 + 0.06 * vis_keys.index(key),  # Offset each colorbar
                                        thickness=10,
                                        len=0.6,  # Shorter length
                                        y=0.5,    # Position higher
                                        yanchor="middle",
                                        tickfont=dict(size=8)
                                    ) if show_colorbar else None,
                                    cmin=cmin,
                                    cmax=cmax
                                ),
                                name=f'{key}' if i == 0 else None,  # Only show legend for first timestep
                                legendgroup=key,  # Group legend entries
                                showlegend=(i == 0),  # Only show legend for first timestep
                                hovertemplate=f'<b>{key}</b> t={t:.2f}<br>' +
                                             'X: %{x:.3f}<br>' +
                                             'Y: %{y:.3f}<br>' +
                                             'Z: %{z:.3f}<br>' +
                                             'Occupancy: %{marker.color:.3f}<br>' +
                                             '<extra></extra>'
                            ), row=row, col=col)
                
                # Add target points if available
                if 'target_point' in voxel_grid:
                    target_point = voxel_grid['target_point']
                    if target_point is not None:
                        if target_point.ndim == 1:
                            target_point = target_point.reshape(1, -1)
                        
                        fig.add_trace(go.Scatter3d(
                            x=target_point[:, 0],
                            y=target_point[:, 1],
                            z=target_point[:, 2],
                            mode='markers',
                            marker=dict(
                                size=4,
                                color='black',
                                symbol='diamond',
                            ),
                            name='Target Point' if i == 0 else None,
                            legendgroup='target',
                            showlegend=(i == 0),
                            hovertemplate=f'<b>Target Point</b> t={t:.2f}<br>' +
                                         'X: %{x:.3f}<br>' +
                                         'Y: %{y:.3f}<br>' +
                                         'Z: %{z:.3f}<br>' +
                                         '<extra></extra>'
                        ), row=row, col=col)
        
        # Update layout for all scenes if 3D
        if not is_slice:
            # Update all 3D scene layouts
            scene_updates = {}
            for i in range(min(num_steps, rows * cols)):
                scene_key = f'scene{i+1}' if i > 0 else 'scene'
                scene_updates[scene_key] = dict(
                    xaxis_title='X',
                    yaxis_title='Y',
                    zaxis_title='Z',
                    xaxis=dict(range=[-0.5, 0.5]),
                    yaxis=dict(range=[-0.5, 0.5]),
                    zaxis=dict(range=[-0.5, 0.5]),
                    camera=dict(eye=dict(x=1.2, y=1.5, z=1.2)),
                    aspectmode='cube'
                )
            fig.update_layout(**scene_updates)
        
        # Common layout updates
        # Adjust top margin for slice plots to accommodate both overall and subplot titles
        top_margin = 100 if is_slice else 50
        
        fig.update_layout(
            title=f'Combined Interactive Voxels - {name_from_keys}',
            showlegend=True,
            legend=dict(
                orientation="h",  # Horizontal orientation to save space
                x=0.5,           # Center horizontally
                y=1,          # Position above the plots
                xanchor="center", # Center anchor
                yanchor="bottom",   # Anchor from bottom
                bgcolor="rgba(255,255,255,0.9)",  # Semi-transparent white background
                bordercolor="rgba(0,0,0,0.2)",    # Light border
                borderwidth=1,
                # font=dict(size=9)  # Smaller font size to save space
            ),
            width=400 * cols,    # No extra width needed
            height=400 * rows + 80,  # Add extra height for legend below
            margin=dict(l=50, r=50, b=50, t=top_margin)  # Increased top margin for slice plots
        )
        
        return fig
