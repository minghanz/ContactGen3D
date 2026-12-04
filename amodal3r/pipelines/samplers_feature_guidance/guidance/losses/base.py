"""
Base interface for guidance loss computation.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any
import torch

from ..core.data_structures import LossComputation, GuidanceInputs, GuidanceContext


class GuidanceLoss(ABC):
    """Base class for all guidance loss strategies.

    Responsible for computing the loss given target points and current state.
    Does NOT handle gradient computation or iteration - that's handled by
    GradientComputer and IterationStrategy.
    """

    @abstractmethod
    def compute_loss(
        self,
        x_0: torch.Tensor,
        voxel_grid: torch.Tensor,
        context: GuidanceContext,
        inputs: GuidanceInputs,
        config: Any,
        **model_kwargs
    ) -> LossComputation:
        """Compute the guidance loss.

        Args:
            x_0: Predicted denoised state [B, C, D, H, W]
            voxel_grid: Current voxel occupancy [B, 1, D, H, W]
            context: Runtime context (model, decoder, cond, step_idx, reference_x_0, etc.)
            inputs: Guidance inputs (target_points, target_directions)
            config: GuidanceConfig
            **model_kwargs: Additional parameters for model inference (rarely used by loss)

        Returns:
            LossComputation containing loss value and detailed information
        """
        pass

    @abstractmethod
    def get_loss_space(self) -> str:
        """Return the space in which loss is computed ('voxel' or 'feature')."""
        pass
