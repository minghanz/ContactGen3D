"""
Guidance module for flow matching diffusion models.

Provides a clean, modular architecture for various guidance strategies:
- Interpolation guidance (connecting points to occupied voxels)
- Template matching guidance (copying patterns from reference)
- x0-based and xt-based gradient computation
- Single-step, multi-gradient, and recurrent iteration strategies
"""

from .core.data_structures import GuidanceConfig, GuidanceResult, LossComputation
from .core.orchestrator import GuidanceOrchestrator
from .core.factory import (
    create_guidance_orchestrator,
    create_interpolation_guidance,
    create_template_guidance
)

__all__ = [
    # Data structures
    'GuidanceConfig',
    'GuidanceResult',
    'LossComputation',

    # Main interface
    'GuidanceOrchestrator',

    # Factory functions
    'create_guidance_orchestrator',
    'create_interpolation_guidance',
    'create_template_guidance',
]
