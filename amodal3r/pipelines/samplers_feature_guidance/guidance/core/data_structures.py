"""
Core data structures for guidance computation.
"""
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple, Callable, List
import torch

@dataclass
class FeatureConfig:
    """Configuration for feature extraction."""

    # Feature source: 'x0', 'xt', or 'dit_intermediate'
    feature_source: str = 'x0'

    # If dit_intermediate, which layer to extract from
    dit_layer: Optional[str] = None

    def __post_init__(self):
        assert self.feature_source in ['x0', 'xt', 'dit_intermediate']
        if self.feature_source == 'dit_intermediate':
            assert self.dit_layer is not None, "dit_layer required for dit_intermediate features"


@dataclass
class GuidanceConfig:
    """Configuration for guidance computation."""

    # Guidance type
    guidance_type: str  # 'interpolation' or 'template'
    
    # Template-specific
    loss_space: str  # 'voxel' or 'feature'
    feature_loss_type: str = 'l2'  # 'l2' or 'cosine' - loss type for feature space matching

    # Interpolation-specific
    interpolation_method: Optional[str] = None  # 'nearest_line' or 'sampled_ray'

    # Sampled ray specific (when interpolation_method='sampled_ray')
    num_rays: int = 100  # Number of rays to sample
    max_ray_length: Optional[float] = None  # Maximum ray length in voxel units
    positive_angle_threshold: float = 60.0  # Degrees - rays within this angle are encouraged
    negative_angle_threshold: float = 120.0  # Degrees - rays beyond this angle are penalized
    w_positive: float = 1.0  # Weight for positive (encouraged) rays
    w_negative: float = 0.0  # Weight for negative (penalized) rays

    # Gradient computation
    gradient_mode: str = 'x0'  # 'x0' or 'xt'
    xt_method: Optional[str] = None  # 'xt_direct', 'xt_principled', 'xt_lgd', 'xt_sampling', 'xt_sampling_jacobian'

    # Iteration strategy
    num_recurrent: int = 1  # Number of recurrent iterations (outer loop)
    num_multigrad: int = 1  # Number of multigrad iterations (inner loop, x0-only)

    # Guidance strength
    guidance_strength: float = 1.0

    # Other parameters
    num_grad_points: Optional[int] = None

    # Feature extraction configuration (for feature-based guidance)
    feature_config: Optional[FeatureConfig] = None

    # Voxel grid parameters
    voxel_resolution: Optional[Tuple[int, int, int]] = (64, 64, 64)
    voxel_bounds: Optional[Tuple[float, float]] = (-0.5, 0.5)

    def __post_init__(self):
        """Validate configuration."""
        assert self.guidance_type in ['interpolation', 'template']
        assert self.loss_space in ['voxel', 'feature']
        assert self.gradient_mode in ['x0', 'xt']

        if self.guidance_type == 'interpolation':
            assert self.loss_space == 'voxel', "Interpolation only supports voxel space"
            assert self.interpolation_method in ['nearest_line', 'sampled_ray']

        if self.gradient_mode == 'xt':
            assert self.xt_method is not None
            assert self.num_multigrad == 1, "MultiGrad only available for x0 gradient mode"

        if self.loss_space == 'feature':
            assert self.feature_config is not None, "feature_config required for feature-based guidance"
            assert self.feature_loss_type in ['l2', 'cosine'], "feature_loss_type must be 'l2' or 'cosine' when using feature space"


@dataclass
class GuidanceResult:
    """Result of guidance computation.

    Contains the guidance velocity (g), predicted velocity (v), and updated state.
    """

    # The guidance velocity component (g)
    guidance_velocity: torch.Tensor

    # The predicted velocity from model (v)
    # Returned to avoid duplicate inference in caller
    predicted_velocity: torch.Tensor

    # Updated state after applying guidance (x_t_prev = x_t - dt * (v + guidance_strength * g))
    # This handles temporal progression
    x_t_prev: torch.Tensor

    # Optional: intermediate results for visualization/debugging
    debug_info: Optional[Dict[str, Any]] = None


@dataclass
class LossComputation:
    """Result of loss computation at a single point/batch."""

    # The computed loss value
    loss: torch.Tensor

    # Detailed loss components
    loss_dict: Dict[str, torch.Tensor]

    # Optional: source information (guidance voxels, template points, etc.)
    # Merged with visualization_dict - contains intermediate computation details
    # and visualization data for VoxelVisualizer
    source_info: Optional[Dict[str, Any]] = None


@dataclass
class GuidanceIntermediates:
    """Intermediate results from guidance computation.

    Contains intermediate values that may be useful for visualization,
    logging, or downstream processing.
    """

    # Predicted x_0 from first model inference (before guidance)
    # This is the "unguided" x_0 prediction
    x_0_pred: torch.Tensor

    # Loss information
    total_loss: torch.Tensor
    loss_dict: Dict[str, Any]

    # Optional: error metrics for evaluation
    error_dict: Optional[Dict[str, Any]] = None

    # Optional: additional intermediate values
    # Could include: refined x_0 from multigrad, intermediate xt values, etc.
    extras: Optional[Dict[str, Any]] = None


@dataclass
class GuidanceInputs:
    """Input-specific guidance parameters (vary per sample).

    These define WHERE and HOW to guide the generation.
    """
    target_points: Optional[torch.Tensor] = None  # [N, 3] in world coords
    target_directions: Optional[torch.Tensor] = None  # [N, 3]


@dataclass
class GuidanceContext:
    """Runtime context for guidance computation.

    Contains all supporting data structures and runtime state needed
    for guidance computation at a specific timestep.
    """
    # Current state in the denoising trajectory
    x_t: torch.Tensor  # [B, C, D, H, W] - current noisy state
    t: torch.Tensor  # Current timestep (scalar tensor)
    t_prev: torch.Tensor  # Previous timestep (scalar tensor)
    step_idx: int  # Current step index

    # Model components (required for loss computation)
    model: Any  # DiT model
    decoder: Any  # Voxel decoder
    cond: Any  # Conditioning

    # Optional components
    feature_extractor: Optional[Any] = None  # For DiT intermediate features

    # Recurrence tracking
    recurrent_iter: Optional[int] = None  # Current recurrent iteration index (for debugging)

    # Template-specific data (only populated for drag/template guidance)
    # These are current step's references, not full trajectory lists
    reference_x_0: Optional[torch.Tensor] = None  # [B, C, D, H, W] - Current step's reference x_0
    reference_x_t: Optional[torch.Tensor] = None  # [B, C, D, H, W] - Current step's reference x_t (for feature mode)
    reference_ss_0_laststep: Optional[torch.Tensor] = None  # [B, 1, D, H, W] - Final template voxels
