"""Feature pyramid network on top of torchvision's ``FeaturePyramidNetwork``.

Equivalent to mmdet's ``FPN`` with ``add_extra_convs=False``, the HOD-Net neck: 1x1 lateral
convolutions, nearest-neighbour top-down upsampling to the exact size of the finer map, 3x3
output convolutions, and one extra coarsest level from a stride-2 ``max_pool2d`` with kernel 1
on the last output. Weights convert with :func:`eosgg.models.convert.convert_fpn`.
"""

from collections import OrderedDict
from collections.abc import Sequence

import torch
from torch import nn
from torchvision.ops import FeaturePyramidNetwork
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

__all__ = ["FPN"]


class FPN(nn.Module):
    """Feature pyramid with ``len(in_channels) + 1`` levels of ``out_channels`` channels.

    Args:
        in_channels: Channels of the backbone maps, finest first.
        out_channels: Channels of every pyramid level.
    """

    def __init__(self, in_channels: Sequence[int], out_channels: int = 256) -> None:
        """Build the lateral and output convolutions.

        Args:
            in_channels: Channels of the backbone maps, finest first.
            out_channels: Channels of every pyramid level.
        """
        super().__init__()
        self.out_channels = out_channels
        self.num_levels = len(in_channels) + 1
        self.fpn = FeaturePyramidNetwork(
            list(in_channels), out_channels, extra_blocks=LastLevelMaxPool()
        )
        # mmdet initialises the FPN convolutions with Xavier-uniform weights and zero biases.
        for module in self.fpn.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Build the pyramid.

        Args:
            features: Backbone maps, finest first; map ``i`` has shape ``(B, in_channels[i],
                H_i, W_i)``.

        Returns:
            ``len(features) + 1`` maps of shape ``(B, out_channels, H_i, W_i)``, finest first;
            the last one has half the size (rounded up) of the coarsest input.
        """
        named = OrderedDict((str(i), f) for i, f in enumerate(features))
        return list(self.fpn(named).values())
