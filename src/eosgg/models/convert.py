"""Convert mmdet / mmrotate state dicts into eosgg module state dicts.

The HOD-Net checkpoints of the STAR toolkit were trained with mmdet 2.x and mmrotate 0.3.
Each function here takes the state dict of one mmdet component (keys without the component
prefix, e.g. ``stages.0.blocks.0.norm1.weight`` for the backbone) and returns the state dict of
the matching eosgg module. Tensors are reused, not copied, unless they must be permuted.
"""

import re
from collections.abc import Mapping, Sequence

import torch

__all__ = [
    "convert_fpn",
    "convert_roi_head",
    "convert_rpn_head",
    "convert_swin",
    "relative_position_index",
    "strip_prefix",
]

_BLOCK = re.compile(r"stages\.(\d+)\.blocks\.(\d+)\.(.+)")
_DOWNSAMPLE = re.compile(r"stages\.(\d+)\.downsample\.(norm|reduction)\.(weight|bias)")
_BLOCK_PARTS = {
    "norm1.": "norm1.",
    "norm2.": "norm2.",
    "attn.w_msa.qkv.": "attn.qkv.",
    "attn.w_msa.proj.": "attn.proj.",
    "attn.w_msa.relative_position_bias_table": "attn.relative_position_bias_table",
    "ffn.layers.0.0.": "mlp.0.",
    "ffn.layers.1.": "mlp.3.",
}


def strip_prefix(state: Mapping[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    """Select the entries under a prefix and remove it from their keys.

    Args:
        state: Full state dict, e.g. a detector checkpoint.
        prefix: Component prefix including the trailing dot, e.g. ``"backbone."``.

    Returns:
        The selected entries keyed without the prefix.
    """
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def relative_position_index(window_size: int) -> torch.Tensor:
    """Index into a Swin relative-position bias table for every pair of window tokens.

    Args:
        window_size: Window side ``w``.

    Returns:
        ``(w**4,)`` int64 indices: for tokens ``p`` and ``q`` (row-major in the window),
        ``(hp - hq + w - 1) * (2w - 1) + (wp - wq + w - 1)``.
    """
    coords = torch.stack(
        torch.meshgrid(torch.arange(window_size), torch.arange(window_size), indexing="ij")
    ).flatten(1)
    relative = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (window_size - 1)
    return (relative[..., 0] * (2 * window_size - 1) + relative[..., 1]).flatten()


def convert_swin(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert an mmdet ``SwinTransformer`` state dict for ``eosgg.models.backbones.SwinBackbone``.

    Key mapping: ``patch_embed.projection`` -> ``features.0.0``, ``patch_embed.norm`` ->
    ``features.0.2``, ``stages.i.blocks.j.*`` -> ``features.{2i+1}.j.*`` (``attn.w_msa.*`` ->
    ``attn.*``, ``ffn.layers.0.0`` -> ``mlp.0``, ``ffn.layers.1`` -> ``mlp.3``),
    ``stages.i.downsample.*`` -> ``features.{2i+2}.*`` and ``norm{i}`` -> ``norms.{i}``.

    mmdet's patch merging concatenates the 2x2 neighbours with ``nn.Unfold`` (channel-major:
    index ``c * 4 + 2 * row + col``) while torchvision concatenates whole neighbour maps
    (``x[0::2, 0::2], x[1::2, 0::2], x[0::2, 1::2], x[1::2, 1::2]``: index
    ``(row + 2 * col) * C + c``), so the merging norm and reduction weights are permuted.
    ``relative_position_index`` buffers are rebuilt from the window size.

    Args:
        state: mmdet backbone state dict, keys without the ``backbone.`` prefix.

    Returns:
        State dict for ``SwinBackbone``.

    Raises:
        KeyError: If a key is not part of an mmdet Swin state dict.
    """
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if key.endswith("relative_position_index"):
            continue
        if key.startswith("patch_embed.projection."):
            out["features.0.0." + key.removeprefix("patch_embed.projection.")] = value
        elif key.startswith("patch_embed.norm."):
            out["features.0.2." + key.removeprefix("patch_embed.norm.")] = value
        elif match := _BLOCK.fullmatch(key):
            stage, block, rest = int(match[1]), match[2], match[3]
            target = f"features.{2 * stage + 1}.{block}."
            for source, renamed in _BLOCK_PARTS.items():
                if rest.startswith(source):
                    out[target + renamed + rest.removeprefix(source)] = value
                    break
            else:
                raise KeyError(f"unexpected Swin block key: {key}")
            if rest == "attn.w_msa.relative_position_bias_table":
                window = (round(value.shape[0] ** 0.5) + 1) // 2
                out[target + "attn.relative_position_index"] = relative_position_index(window)
        elif match := _DOWNSAMPLE.fullmatch(key):
            stage, part = int(match[1]), match[2]
            channels = value.shape[-1] // 4
            out[f"features.{2 * stage + 2}.{part}.{match[3]}"] = value[
                ..., _unfold_to_cat(channels)
            ]
        elif match := re.fullmatch(r"norm(\d+)\.(weight|bias)", key):
            out[f"norms.{match[1]}.{match[2]}"] = value
        else:
            raise KeyError(f"unexpected Swin key: {key}")
    return out


def convert_fpn(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert an mmdet ``FPN`` state dict for :class:`eosgg.models.necks.FPN`.

    ``lateral_convs.i.conv`` -> ``fpn.inner_blocks.i.0`` and ``fpn_convs.i.conv`` ->
    ``fpn.layer_blocks.i.0``.

    Args:
        state: mmdet neck state dict, keys without the ``neck.`` prefix.

    Returns:
        State dict for ``FPN``.

    Raises:
        KeyError: If a key is not part of an mmdet FPN state dict (e.g. extra convolutions).
    """
    names = {"lateral_convs": "inner_blocks", "fpn_convs": "layer_blocks"}
    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        match = re.fullmatch(r"(lateral_convs|fpn_convs)\.(\d+)\.conv\.(weight|bias)", key)
        if match is None:
            raise KeyError(f"unexpected FPN key: {key}")
        out[f"fpn.{names[match[1]]}.{match[2]}.0.{match[3]}"] = value
    return out


def convert_rpn_head(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert an mmrotate ``OrientedRPNHead`` state dict for ``OrientedRPNHead``.

    The parameter names (``rpn_conv``, ``rpn_cls``, ``rpn_reg``) and layouts are the same.

    Args:
        state: mmrotate RPN head state dict, keys without the ``rpn_head.`` prefix.

    Returns:
        State dict for :class:`eosgg.models.detectors.rpn.OrientedRPNHead`.

    Raises:
        KeyError: If a key is not part of an oriented RPN head state dict.
    """
    for key in state:
        if re.fullmatch(r"rpn_(conv|cls|reg)\.(weight|bias)", key) is None:
            raise KeyError(f"unexpected RPN head key: {key}")
    return dict(state)


def convert_roi_head(
    state: Mapping[str, torch.Tensor], class_order: Sequence[int] | None = None
) -> dict[str, torch.Tensor]:
    """Convert an mmrotate ``OrientedStandardRoIHead`` state dict for ``OrientedRoIHead``.

    The box head keeps its names under ``bbox_head.``; the classifier rows are reordered from
    mmdet's ``(class_0, ..., class_{C-1}, background)`` to eosgg's ``(background, class_1,
    ..., class_C)``.

    Args:
        state: mmrotate RoI head state dict, keys without the ``roi_head.`` prefix.
        class_order: For each eosgg class ``1 .. C`` in order, the index of the matching
            mmdet class. ``None`` keeps mmdet's order (eosgg class ``i`` = mmdet ``i - 1``).

    Returns:
        State dict for :class:`eosgg.models.detectors.roi_head.OrientedRoIHead`.

    Raises:
        KeyError: If a key is not part of a shared-2FC rotated box head state dict.
        ValueError: If ``class_order`` is not a permutation of the mmdet classes.
    """
    out: dict[str, torch.Tensor] = {}
    for key in state:
        if re.fullmatch(r"bbox_head\.(shared_fcs\.[01]|fc_cls|fc_reg)\.(weight|bias)", key) is None:
            raise KeyError(f"unexpected RoI head key: {key}")
    num_classes = state["bbox_head.fc_cls.weight"].shape[0] - 1
    order = list(range(num_classes)) if class_order is None else list(class_order)
    if sorted(order) != list(range(num_classes)):
        raise ValueError(f"class_order must be a permutation of 0..{num_classes - 1}")
    rows = torch.tensor([num_classes, *order])
    for key, value in state.items():
        out[key] = value[rows] if key.startswith("bbox_head.fc_cls.") else value
    return out


def _unfold_to_cat(channels: int) -> torch.Tensor:
    """Permutation from mmdet's ``nn.Unfold`` merge order to torchvision's concat order.

    Args:
        channels: Channels ``C`` of the merged map (the merged vector has ``4C``).

    Returns:
        ``(4C,)`` int64 index ``perm`` with ``torchvision[..., t] = mmdet[..., perm[t]]``.
    """
    t = torch.arange(4 * channels)
    neighbour, channel = t // channels, t % channels
    row, col = neighbour % 2, neighbour // 2
    return channel * 4 + row * 2 + col
