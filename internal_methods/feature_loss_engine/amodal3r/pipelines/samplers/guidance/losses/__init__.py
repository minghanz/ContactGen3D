from .base import GuidanceLoss
from .interpolation_loss import InterpolationLoss
from .template_loss import TemplateLoss

__all__ = [
    'GuidanceLoss',
    'InterpolationLoss',
    'TemplateLoss',
]