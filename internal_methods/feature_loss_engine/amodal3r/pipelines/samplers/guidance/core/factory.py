"""
Factory for creating guidance orchestrators.

Provides a simple interface to create the full guidance stack.
"""
from typing import Optional
from .data_structures import GuidanceConfig
from .orchestrator import GuidanceOrchestrator
from ..losses.interpolation_loss import InterpolationLoss
from ..losses.template_loss import TemplateLoss
from ..gradients.x0_gradient import X0Gradient
from ..gradients.xt_gradient import XtGradient


def create_guidance_orchestrator(
    config: GuidanceConfig,
    sigma_min: float = 0.0,
    recurrent_dt_fraction: float = 0.1
) -> GuidanceOrchestrator:
    """Create a complete guidance orchestrator from config.

    Args:
        config: GuidanceConfig specifying all parameters
        sigma_min: Minimum noise scale for flow matching
        recurrent_dt_fraction: Fraction of timestep for recurrent updates

    Returns:
        GuidanceOrchestrator ready to use
    """
    # Step 1: Create loss strategy based on guidance type
    if config.guidance_type == 'interpolation':
        loss_strategy = InterpolationLoss(method=config.interpolation_method)
    elif config.guidance_type == 'template':
        # Only pass feature_loss_type when using feature space
        template_loss_kwargs = {'loss_space': config.loss_space}
        if config.loss_space == 'feature':
            template_loss_kwargs['feature_loss_type'] = config.feature_loss_type
        loss_strategy = TemplateLoss(**template_loss_kwargs)
    else:
        raise ValueError(f"Unknown guidance_type: {config.guidance_type}")

    # Step 2: Create gradient computer based on gradient mode
    # The gradient computer governs the whole process including recurrent and multigrad iterations
    if config.gradient_mode == 'x0':
        gradient_computer = X0Gradient(
            sigma_min=sigma_min,
            recurrent_dt_fraction=recurrent_dt_fraction
        )
    elif config.gradient_mode == 'xt':
        gradient_computer = XtGradient(
            method=config.xt_method,
            sigma_min=sigma_min,
            recurrent_dt_fraction=recurrent_dt_fraction,
            num_samples=config.num_grad_points or 10,
            max_lambda=100.0,
            jacobian_reg=1e-4
        )
    else:
        raise ValueError(f"Unknown gradient_mode: {config.gradient_mode}")

    # Step 3: Create orchestrator
    # No need for iteration strategy - gradient computer handles everything
    orchestrator = GuidanceOrchestrator(
        loss_strategy=loss_strategy,
        gradient_computer=gradient_computer,
        config=config
    )

    return orchestrator


def create_interpolation_guidance(
    method: str = 'nearest_line',
    gradient_mode: str = 'x0',
    xt_method: Optional[str] = None,
    guidance_strength: float = 1.0,
    num_recurrent: int = 1,
    num_multigrad: int = 1,
    voxel_resolution: tuple = (64, 64, 64),
    voxel_bounds: tuple = (-0.5, 0.5),
    num_grad_points: Optional[int] = None,
    sigma_min: float = 0.0,
    recurrent_dt_fraction: float = 0.1
) -> GuidanceOrchestrator:
    """Create interpolation-based guidance orchestrator.

    Args:
        method: 'nearest_line' or 'sampled_ray'
        gradient_mode: 'x0' or 'xt'
        xt_method: Method for xt-based guidance (required if gradient_mode='xt')
        guidance_strength: Strength of guidance
        num_recurrent: Number of recurrent iterations (outer loop, both x0 and xt)
        num_multigrad: Number of multigrad iterations (inner loop, x0-only)
        voxel_resolution: Voxel grid resolution
        voxel_bounds: Voxel grid bounds (min, max)
        num_grad_points: Number of gradient points for sampled_ray
        sigma_min: Minimum noise scale
        recurrent_dt_fraction: Fraction of timestep for recurrent updates

    Returns:
        GuidanceOrchestrator
    """
    config = GuidanceConfig(
        guidance_type='interpolation',
        loss_space='voxel',
        interpolation_method=method,
        gradient_mode=gradient_mode,
        xt_method=xt_method,
        num_recurrent=num_recurrent,
        num_multigrad=num_multigrad,
        guidance_strength=guidance_strength,
        num_grad_points=num_grad_points,
        voxel_resolution=voxel_resolution,
        voxel_bounds=voxel_bounds
    )

    return create_guidance_orchestrator(config, sigma_min=sigma_min, recurrent_dt_fraction=recurrent_dt_fraction)


def create_template_guidance(
    loss_space: str = 'voxel',
    gradient_mode: str = 'x0',
    xt_method: Optional[str] = None,
    guidance_strength: float = 1.0,
    num_recurrent: int = 1,
    num_multigrad: int = 1,
    voxel_resolution: tuple = (64, 64, 64),
    voxel_bounds: tuple = (-0.5, 0.5),
    feature_layer: Optional[str] = None,
    feature_loss_type: str = 'l2',
    sigma_min: float = 0.0,
    recurrent_dt_fraction: float = 0.1
) -> GuidanceOrchestrator:
    """Create template matching guidance orchestrator.

    Args:
        loss_space: 'voxel' or 'feature'
        gradient_mode: 'x0' or 'xt'
        xt_method: Method for xt-based guidance (required if gradient_mode='xt')
        guidance_strength: Strength of guidance
        num_recurrent: Number of recurrent iterations (outer loop, both x0 and xt)
        num_multigrad: Number of multigrad iterations (inner loop, x0-only)
        voxel_resolution: Voxel grid resolution
        voxel_bounds: Voxel grid bounds (min, max)
        feature_layer: Feature layer for feature-based matching
        feature_loss_type: 'l2' or 'cosine' - loss type for feature space matching
        sigma_min: Minimum noise scale
        recurrent_dt_fraction: Fraction of timestep for recurrent updates

    Returns:
        GuidanceOrchestrator
    """
    config = GuidanceConfig(
        guidance_type='template',
        loss_space=loss_space,
        gradient_mode=gradient_mode,
        xt_method=xt_method,
        num_recurrent=num_recurrent,
        num_multigrad=num_multigrad,
        guidance_strength=guidance_strength,
        feature_layer=feature_layer,
        feature_loss_type=feature_loss_type,
        voxel_resolution=voxel_resolution,
        voxel_bounds=voxel_bounds
    )

    return create_guidance_orchestrator(config, sigma_min=sigma_min, recurrent_dt_fraction=recurrent_dt_fraction)
