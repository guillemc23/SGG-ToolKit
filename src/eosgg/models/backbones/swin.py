"""Swin Transformer backbone with multi-scale outputs, built on torchvision's Swin blocks.

The module tree follows ``torchvision.models.SwinTransformer`` (``features.0`` is the patch
embedding, ``features.1/3/5/7`` the four stages and ``features.2/4/6`` the patch-merging
layers), so torchvision ImageNet weights load into it directly. On top of that, one LayerNorm
per stage (``norms``) normalises the stage outputs handed to the neck, as mmdet's
``SwinTransformer`` does with ``norm0`` .. ``norm3``.

The outputs equal mmdet's ``SwinTransformer`` (the HOD-Net backbone) for any input size, given
weights converted with :func:`eosgg.models.convert.convert_swin`. Two details differ
from plain torchvision and are handled here:

- **Shifted windows on small maps.** torchvision skips the window shift when a padded feature
  map fits in a single window; mmdet still shifts and masks. :class:`WindowAttention` always
  shifts, like mmdet. The two only differ when a stage's padded map is at most one window
  (inputs of about 224 px or less).
- **Input padding.** Inputs whose sides are not multiples of the patch size are zero-padded at
  the bottom and right before the patch embedding (mmdet's ``corner`` padding); torchvision's
  strided convolution would drop the remainder instead.

Attention uses ``torch.nn.functional.scaled_dot_product_attention``, which matches mmdet's
explicit softmax attention to floating-point rounding.
"""

from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.models.swin_transformer import (
    PatchMerging,
    ShiftedWindowAttention,
    SwinTransformerBlock,
)
from torchvision.ops.misc import Permute

__all__ = ["SwinBackbone", "SwinConfig", "WindowAttention", "swin_large", "window_attention"]

# mmdet's value for masked attention logits between different shifted regions.
_MASK_VALUE = -100.0


@dataclass(frozen=True)
class SwinConfig:
    """Swin Transformer hyper-parameters.

    Attributes:
        embed_dim: Channels of the first stage; stage ``i`` has ``embed_dim * 2**i``.
        depths: Number of blocks per stage.
        num_heads: Attention heads per stage.
        window_size: Side of the square attention windows, in feature pixels.
        patch_size: Side of the square patches of the patch embedding, in pixels.
        mlp_ratio: Hidden width of the block MLPs relative to the stage width.
        drop_path_rate: Largest stochastic-depth probability (reached by the last block; the
            probability grows linearly from 0 over the blocks).
        use_checkpoint: Recompute block activations in the backward pass to save memory.
    """

    embed_dim: int = 192
    depths: tuple[int, ...] = (2, 2, 18, 2)
    num_heads: tuple[int, ...] = (6, 12, 24, 48)
    window_size: int = 7
    patch_size: int = 4
    mlp_ratio: float = 4.0
    drop_path_rate: float = 0.2
    use_checkpoint: bool = False

    @property
    def out_channels(self) -> tuple[int, ...]:
        """Channels of the four output maps.

        Returns:
            ``embed_dim * 2**i`` for every stage ``i``.
        """
        return tuple(self.embed_dim * 2**i for i in range(len(self.depths)))


def window_attention(
    x: torch.Tensor,
    qkv: nn.Linear,
    proj: nn.Linear,
    relative_position_bias: torch.Tensor,
    window_size: int,
    num_heads: int,
    shift_size: int,
    attention_dropout: float = 0.0,
    dropout: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    """(Shifted) window multi-head self-attention with relative position bias.

    The map is zero-padded at the bottom and right to a multiple of the window size, rolled
    by ``-shift_size`` when ``shift_size > 0`` (even if the padded map is a single window, as
    in mmdet), split into windows, attended within each window, and put back.

    Args:
        x: Features of shape ``(B, H, W, C)``.
        qkv: Linear layer ``C -> 3C`` producing queries, keys and values.
        proj: Output linear layer ``C -> C``.
        relative_position_bias: Bias of shape ``(1, num_heads, window_size**2,
            window_size**2)`` added to the attention logits.
        window_size: Window side.
        num_heads: Number of attention heads; must divide ``C``.
        shift_size: Cyclic shift of the windows, ``0`` for regular windows.
        attention_dropout: Dropout on the attention weights (training only).
        dropout: Dropout on the output (training only).
        training: Whether dropout is active.

    Returns:
        Features of shape ``(B, H, W, C)``.
    """
    batch, height, width, channels = x.shape
    pad_b = (window_size - height % window_size) % window_size
    pad_r = (window_size - width % window_size) % window_size
    x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
    pad_h, pad_w = height + pad_b, width + pad_r
    if shift_size > 0:
        x = torch.roll(x, shifts=(-shift_size, -shift_size), dims=(1, 2))

    rows, cols = pad_h // window_size, pad_w // window_size
    tokens = window_size * window_size
    windows = (
        x.view(batch, rows, window_size, cols, window_size, channels)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch * rows * cols, tokens, channels)
    )
    head_dim = channels // num_heads
    q, k, v = (
        qkv(windows).reshape(-1, tokens, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    )
    bias = relative_position_bias
    if shift_size > 0:
        mask = _shift_mask(pad_h, pad_w, window_size, shift_size, x.device, x.dtype)
        # (B * nW, heads, T, T): bias per head plus mask per window.
        bias = (bias + mask[:, None]).repeat(batch, 1, 1, 1)
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=bias.to(q.dtype), dropout_p=attention_dropout if training else 0.0
    )
    out = proj(out.transpose(1, 2).reshape(-1, tokens, channels))
    out = F.dropout(out, p=dropout, training=training)

    out = (
        out.view(batch, rows, cols, window_size, window_size, channels)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(batch, pad_h, pad_w, channels)
    )
    if shift_size > 0:
        out = torch.roll(out, shifts=(shift_size, shift_size), dims=(1, 2))
    return out[:, :height, :width, :].contiguous()


def _shift_mask(
    pad_h: int,
    pad_w: int,
    window_size: int,
    shift_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Attention mask that keeps shifted windows from mixing regions that were not adjacent.

    Args:
        pad_h: Padded map height (a multiple of ``window_size``).
        pad_w: Padded map width (a multiple of ``window_size``).
        window_size: Window side.
        shift_size: Cyclic shift.
        device: Device of the mask.
        dtype: Floating dtype of the mask.

    Returns:
        Mask of shape ``(nW, T, T)`` with ``nW = (pad_h / ws) * (pad_w / ws)`` windows and
        ``T = ws**2`` tokens: ``0`` between tokens of the same region, ``-100`` otherwise.
    """
    region = torch.zeros(pad_h, pad_w, device=device, dtype=dtype)
    slices = ((0, -window_size), (-window_size, -shift_size), (-shift_size, None))
    count = 0
    for h0, h1 in slices:
        for w0, w1 in slices:
            region[h0:h1, w0:w1] = count
            count += 1
    region = (
        region.view(pad_h // window_size, window_size, pad_w // window_size, window_size)
        .permute(0, 2, 1, 3)
        .reshape(-1, window_size * window_size)
    )
    diff = region[:, None, :] - region[:, :, None]
    return torch.where(diff != 0, _MASK_VALUE, 0.0).to(dtype)


class WindowAttention(ShiftedWindowAttention):
    """torchvision's shifted-window attention, shifting like mmdet on every map size.

    Parameters and buffers are those of
    :class:`torchvision.models.swin_transformer.ShiftedWindowAttention`: ``qkv``, ``proj``,
    ``relative_position_bias_table`` and ``relative_position_index``.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Attend within (shifted) windows.

        Args:
            x: Features of shape ``(B, H, W, C)``.

        Returns:
            Features of shape ``(B, H, W, C)``.
        """
        return window_attention(
            x,
            self.qkv,
            self.proj,
            self.get_relative_position_bias(),
            window_size=self.window_size[0],
            num_heads=self.num_heads,
            shift_size=self.shift_size[0],
            attention_dropout=self.attention_dropout,
            dropout=self.dropout,
            training=self.training,
        )


class SwinBackbone(nn.Module):
    """Swin Transformer returning the normalised output of each of its four stages.

    Args:
        config: Hyper-parameters; the default is Swin-L as used by HOD-Net.
    """

    def __init__(self, config: SwinConfig | None = None) -> None:
        """Build the patch embedding, the stages, the patch-merging layers and output norms.

        Args:
            config: Hyper-parameters; the default is Swin-L as used by HOD-Net.

        Raises:
            ValueError: If ``depths`` and ``num_heads`` have different lengths.
        """
        super().__init__()
        self.config = config = config or SwinConfig()
        if len(config.depths) != len(config.num_heads):
            raise ValueError("depths and num_heads must have the same length")
        norm_layer = partial(nn.LayerNorm, eps=1e-5)
        block = partial(SwinTransformerBlock, attn_layer=WindowAttention)
        patch = config.patch_size
        layers: list[nn.Module] = [
            nn.Sequential(
                nn.Conv2d(3, config.embed_dim, kernel_size=patch, stride=patch),
                Permute([0, 2, 3, 1]),
                norm_layer(config.embed_dim),
            )
        ]
        total_blocks = sum(config.depths)
        block_id = 0
        for stage, (depth, heads) in enumerate(zip(config.depths, config.num_heads, strict=True)):
            dim = config.embed_dim * 2**stage
            blocks: list[nn.Module] = []
            for i in range(depth):
                rate = config.drop_path_rate * block_id / max(total_blocks - 1, 1)
                blocks.append(
                    block(
                        dim,
                        heads,
                        window_size=[config.window_size] * 2,
                        shift_size=[0 if i % 2 == 0 else config.window_size // 2] * 2,
                        mlp_ratio=config.mlp_ratio,
                        stochastic_depth_prob=rate,
                        norm_layer=norm_layer,
                    )
                )
                block_id += 1
            layers.append(nn.Sequential(*blocks))
            if stage < len(config.depths) - 1:
                layers.append(PatchMerging(dim, norm_layer))
        self.features = nn.Sequential(*layers)
        self.norms = nn.ModuleList(norm_layer(c) for c in config.out_channels)

    @property
    def out_channels(self) -> tuple[int, ...]:
        """Channels of the four output maps.

        Returns:
            ``embed_dim * 2**i`` for every stage ``i``.
        """
        return self.config.out_channels

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Compute the four stage outputs.

        Args:
            images: Normalised images of shape ``(B, 3, H, W)``.

        Returns:
            One map per stage, of shape ``(B, C_i, ceil(H / (p * 2**i)), ceil(W / (p * 2**i)))``
            with ``p`` the patch size and ``C_i = embed_dim * 2**i``.
        """
        patch = self.config.patch_size
        height, width = images.shape[-2:]
        images = F.pad(images, (0, -width % patch, 0, -height % patch))
        x = self.features[0](images)
        outputs: list[torch.Tensor] = []
        for stage, norm in enumerate(self.norms):
            x = self._run_stage(self.features[2 * stage + 1], x)
            outputs.append(norm(x).permute(0, 3, 1, 2).contiguous())
            if stage < len(self.norms) - 1:
                x = self.features[2 * stage + 2](x)
        return outputs

    def _run_stage(self, stage: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Run the blocks of one stage, with activation checkpointing if configured.

        Args:
            stage: ``nn.Sequential`` of Swin blocks.
            x: Features of shape ``(B, H, W, C)``.

        Returns:
            Features of shape ``(B, H, W, C)``.
        """
        if not (self.config.use_checkpoint and self.training and x.requires_grad):
            out: torch.Tensor = stage(x)
            return out
        for block in stage.children():
            x = checkpoint(block, x, use_reentrant=False)
        return x


def swin_large(drop_path_rate: float = 0.2, use_checkpoint: bool = False) -> SwinBackbone:
    """Swin-L (embed 192, depths 2-2-18-2, heads 6-12-24-48, window 7), the HOD-Net backbone.

    Args:
        drop_path_rate: Largest stochastic-depth probability.
        use_checkpoint: Recompute block activations in the backward pass to save memory.

    Returns:
        Randomly initialised backbone.
    """
    return SwinBackbone(SwinConfig(drop_path_rate=drop_path_rate, use_checkpoint=use_checkpoint))
