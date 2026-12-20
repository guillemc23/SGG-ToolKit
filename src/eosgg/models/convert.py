"""Convert mmdet / mmrotate state dicts into eosgg module state dicts.

The HOD-Net checkpoints of the STAR toolkit were trained with mmdet 2.x and mmrotate 0.3
(OBB detector: Oriented R-CNN) or the toolkit's ``lib_mmdet`` fork (HBB detector: Faster
R-CNN). Both detectors use the same component names, so the same converters serve them; the
box type is read from the RoI regressor's width (:func:`box_type_of`). Each function here
takes the state dict of one mmdet component (keys without the component prefix, e.g.
``stages.0.blocks.0.norm1.weight`` for the backbone) and returns the state dict of the
matching eosgg module. Tensors are reused, not copied, unless they must be permuted.
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from eosgg.models.backbones.swin import SwinConfig
from eosgg.models.detectors.faster_rcnn import FasterRCNN, FasterRCNNConfig
from eosgg.models.detectors.hodnet import HODNet, HODNetConfig
from eosgg.models.detectors.oriented_rcnn import OrientedRCNN, OrientedRCNNConfig
from eosgg.models.detectors.two_stage import BoxType, TwoStageDetector

__all__ = [
    "EOSGG_HODNET_FORMAT",
    "HODNET_BRANCHES",
    "box_type_of",
    "build_detector",
    "convert_fpn",
    "convert_oriented_rcnn",
    "convert_relation_head",
    "convert_roi_head",
    "convert_rpcm_predictor",
    "convert_rpn_head",
    "convert_swin",
    "infer_config",
    "load_hodnet",
    "load_hodnet_branch",
    "load_mmdet_checkpoint",
    "relative_position_index",
    "save_hodnet",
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
    """Convert an mmrotate ``OrientedRPNHead`` or mmdet ``RPNHead`` state dict.

    The parameter names (``rpn_conv``, ``rpn_cls``, ``rpn_reg``) and layouts are the same.

    Args:
        state: RPN head state dict, keys without the ``rpn_head.`` prefix.

    Returns:
        State dict for :class:`eosgg.models.detectors.rpn.OrientedRPNHead` or
        :class:`eosgg.models.detectors.rpn.RPNHead`.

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
    """Convert an mmrotate ``OrientedStandardRoIHead`` or mmdet ``StandardRoIHead`` state dict.

    The box head keeps its names under ``bbox_head.``; the classifier rows are reordered from
    mmdet's ``(class_0, ..., class_{C-1}, background)`` to eosgg's ``(background, class_1,
    ..., class_C)``. A class-specific regressor (HBB) keeps mmdet's class order: its
    ``4 C`` outputs have no background block, and :func:`load_hodnet_branch` does not reorder
    classes of an HBB checkpoint.

    Args:
        state: RoI head state dict, keys without the ``roi_head.`` prefix.
        class_order: For each eosgg class ``1 .. C`` in order, the index of the matching
            mmdet class. ``None`` keeps mmdet's order (eosgg class ``i`` = mmdet ``i - 1``).

    Returns:
        State dict for :class:`eosgg.models.detectors.roi_head.OrientedRoIHead` or
        :class:`eosgg.models.detectors.roi_head.StandardRoIHead`.

    Raises:
        KeyError: If a key is not part of a shared-2FC box head state dict.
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


# RPCM modules that the legacy inference never runs (their weights are dropped).
RPCM_UNUSED = ("project_head2.", "linear_rel_rep2.", "norm_rel_rep2.", "linear_pred.")


def convert_rpcm_predictor(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert a legacy RPCM predictor state dict for ``RPCMPredictor``.

    The module names are kept; the weights of modules that inference never uses
    (:data:`RPCM_UNUSED`) are dropped.

    Args:
        state: Legacy ``RPCM`` state dict, keys without the ``predictor.`` prefix.

    Returns:
        State dict for :class:`eosgg.models.relation.rpcm.RPCMPredictor`.
    """
    return {k: v for k, v in state.items() if not k.startswith(RPCM_UNUSED)}


# Legacy relation-head entries the RPCM path never reads: the maskrcnn box feature extractors
# (the object and union features come from the detector's RoI head).
_RELATION_UNUSED = (
    "box_feature_extractor.",
    "union_feature_extractor.feature_extractor.",
)

# Prefixes of the PPG autoencoders in the legacy relation head, per box type: the attribute the
# legacy code loads them into, then the copy the published checkpoints store.
_PPG_PREFIXES: dict[BoxType, tuple[str, str]] = {
    "obb": ("PPG.", "CF."),
    "hbb": ("PPG_HBB.", "CF_HBB."),
}


def convert_relation_head(
    state: Mapping[str, torch.Tensor], allowed_pairs: torch.Tensor, box_type: BoxType = "obb"
) -> dict[str, torch.Tensor]:
    """Convert a legacy ``ROIRelationHead`` (RPCM) state dict for ``RelationHead``.

    The legacy head holds two PPG pair-pruning models, one per box type, and uses the one of
    its detector. The published RPCM checkpoints store them under ``CF.`` (oriented) and
    ``CF_HBB.`` (horizontal); the legacy code loads the same weights from
    ``best_model_OBB.pth`` into ``PPG.`` and from ``best_model_HBB.pth`` into ``PPG_HBB.``.
    Either prefix of the requested box type is read; the other box type's PPG is dropped.

    Args:
        state: Legacy relation head state dict, keys without the ``roi_heads.relation.``
            prefix.
        allowed_pairs: ``(C + 1, C + 1)`` allowed class pairs of the semantic filter (the
            legacy ``SF_list.json`` is not part of the checkpoint).
        box_type: ``"obb"`` or ``"hbb"``: the box type of the checkpoint's detector.

    Returns:
        State dict for :class:`eosgg.models.relation.head.RelationHead`.

    Raises:
        KeyError: If a key belongs to no known component, or the PPG weights are missing.
    """
    out: dict[str, torch.Tensor] = {}
    attribute, stored = _PPG_PREFIXES[box_type]
    ppg_prefix = attribute if any(k.startswith(attribute) for k in state) else stored
    all_ppg = tuple(p for pair in _PPG_PREFIXES.values() for p in pair)
    for key, value in state.items():
        if key.startswith(_RELATION_UNUSED) or (
            key.startswith(all_ppg) and not key.startswith(ppg_prefix)
        ):
            continue
        if key.startswith("union_feature_extractor.rect_conv."):
            out["rect_conv." + key[len("union_feature_extractor.rect_conv.") :]] = value
        elif key.startswith(ppg_prefix):
            out["ppg." + key[len(ppg_prefix) :]] = value
        elif not key.startswith("predictor."):
            raise KeyError(f"unexpected relation head key: {key}")
    if not any(k.startswith("ppg.") for k in out):
        raise KeyError(
            f"no {box_type} PPG weights ('{attribute}' or '{stored}') in the relation head state "
            "dict"
        )
    predictor = convert_rpcm_predictor(strip_prefix(state, "predictor."))
    out.update({f"predictor.{k}": v for k, v in predictor.items()})
    out["semantic_filter.allowed"] = allowed_pairs.bool()
    return out


# Format tag of the checkpoints written by save_hodnet.
EOSGG_HODNET_FORMAT = "eosgg-hodnet-v1"

# Key suffixes of the two HOD-Net branches: "" works on full-resolution tiles, "_d2" on
# downsampled ones.
HODNET_BRANCHES = ("", "_d2")


def convert_oriented_rcnn(
    state: Mapping[str, torch.Tensor],
    branch: str = "",
    class_order: Sequence[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Convert one detector branch of an mmrotate / mmdet checkpoint.

    Works for both HOD-Net detectors (their component names are the same).

    Args:
        state: Full detector state dict.
        branch: Suffix of the component prefixes, ``""`` for a plain detector or the first
            HOD-Net branch, ``"_d2"`` for the second HOD-Net branch.
        class_order: See :func:`convert_roi_head`.

    Returns:
        State dict for :class:`eosgg.models.detectors.oriented_rcnn.OrientedRCNN` or
        :class:`eosgg.models.detectors.faster_rcnn.FasterRCNN`.

    Raises:
        KeyError: If a component is missing from ``state``.
    """
    converters = {
        "backbone": convert_swin,
        "neck": convert_fpn,
        "rpn_head": convert_rpn_head,
    }
    out: dict[str, torch.Tensor] = {}
    for name, convert in converters.items():
        part = strip_prefix(state, f"{name}{branch}.")
        if not part:
            raise KeyError(f"no '{name}{branch}.' entries in the checkpoint")
        out.update({f"{name}.{k}": v for k, v in convert(part).items()})
    roi = strip_prefix(state, f"roi_head{branch}.")
    if not roi:
        raise KeyError(f"no 'roi_head{branch}.' entries in the checkpoint")
    out.update({f"roi_head.{k}": v for k, v in convert_roi_head(roi, class_order).items()})
    return out


def load_mmdet_checkpoint(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Read an mmdet / mmrotate checkpoint without executing pickled code.

    Args:
        path: ``.pth`` file with ``state_dict`` and ``meta`` entries.

    Returns:
        ``(state_dict, meta)``; tensors are memory-mapped from the file.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state: dict[str, torch.Tensor] = checkpoint.get("state_dict", checkpoint)
    meta: dict[str, Any] = checkpoint.get("meta", {})
    return state, meta


def load_hodnet_branch(
    path: Path,
    branch: str = "",
    class_names: Sequence[str] | None = None,
) -> TwoStageDetector:
    """Build one HOD-Net branch and load its weights from a published checkpoint.

    Args:
        path: HOD-Net checkpoint (``OBB_swin_L_OBD.pth``, ``HBB_swin_L_OBD.pth`` or the
            detector part of an RPCM SGDet checkpoint).
        branch: ``""`` or ``"_d2"``, see :data:`HODNET_BRANCHES`.
        class_names: eosgg class names ``1 .. C`` in order (e.g. ``Vocabulary.classes[1:]``).
            If given, the classifier is reordered to them by name using the checkpoint's
            ``meta["CLASSES"]``; otherwise the checkpoint order is kept.

    Returns:
        The detector (Oriented R-CNN or Faster R-CNN) in eval mode.

    Raises:
        ValueError: If ``branch`` is unknown, if ``class_names`` does not match the
            checkpoint classes, or if an HBB checkpoint would need its classes reordered
            (its class-specific regressor is not reordered).
    """
    if branch not in HODNET_BRANCHES:
        raise ValueError(f"branch must be one of {HODNET_BRANCHES}, got {branch!r}")
    state, meta = load_mmdet_checkpoint(path)
    class_order = None
    if class_names is not None:
        checkpoint_classes = list(meta.get("CLASSES", ()))
        if sorted(checkpoint_classes) != sorted(class_names):
            raise ValueError("class_names do not match the checkpoint classes")
        class_order = [checkpoint_classes.index(name) for name in class_names]
    converted = convert_oriented_rcnn(state, branch, class_order)
    if (
        class_order is not None
        and box_type_of(converted) == "hbb"
        and class_order != sorted(class_order)
    ):
        raise ValueError("reordering the classes of an HBB checkpoint is not supported")
    return build_detector(converted)


def load_hodnet(
    path: Path,
    class_names: Sequence[str] | None = None,
    config: HODNetConfig | None = None,
) -> HODNet:
    """Build HOD-Net with both branches loaded from a checkpoint.

    Reads either a published mmrotate checkpoint (e.g. ``OBB_swin_L_OBD.pth``) or a file
    written by :func:`save_hodnet`.

    Args:
        path: Checkpoint file.
        class_names: eosgg class names ``1 .. C`` in order. For an mmrotate checkpoint the
            classifier is reordered to them (see :func:`load_hodnet_branch`); for an eosgg
            checkpoint they must equal the stored names.
        config: Tiling and merging settings.

    Returns:
        The detector in eval mode.

    Raises:
        ValueError: If ``class_names`` does not match the checkpoint classes.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("format") != EOSGG_HODNET_FORMAT:
        del checkpoint
        full = load_hodnet_branch(path, "", class_names)
        coarse = load_hodnet_branch(path, "_d2", class_names)
        return HODNet(full, coarse, config).eval()
    classes = list(checkpoint["classes"])
    if class_names is not None and list(class_names) != classes:
        raise ValueError("class_names do not match the checkpoint classes")
    branches = [build_detector(checkpoint[name]) for name in ("full", "coarse")]
    return HODNet(branches[0], branches[1], config).eval()


def save_hodnet(model: HODNet, path: Path, class_names: Sequence[str]) -> None:
    """Write both HOD-Net branches as a self-contained eosgg checkpoint.

    Args:
        model: Detector to save.
        path: Output file (parent folders are created).
        class_names: Class names ``1 .. C`` in the model's classifier order.

    Raises:
        ValueError: If the number of names differs from the model's classes.
    """
    if len(class_names) != model.full.roi_head.num_classes:
        raise ValueError(
            f"got {len(class_names)} class names for {model.full.roi_head.num_classes} classes"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": EOSGG_HODNET_FORMAT,
            "classes": list(class_names),
            "full": model.full.state_dict(),
            "coarse": model.coarse.state_dict(),
        },
        path,
    )


def box_type_of(state: Mapping[str, torch.Tensor]) -> BoxType:
    """Box type of a detector from its eosgg state dict.

    Args:
        state: eosgg detector state dict.

    Returns:
        ``"obb"`` if the RoI regressor outputs five oriented deltas, else ``"hbb"``.

    Raises:
        KeyError: If the state dict has no RoI regressor.
    """
    return "obb" if state["roi_head.bbox_head.fc_reg.weight"].shape[0] == 5 else "hbb"


def build_detector(state: Mapping[str, torch.Tensor]) -> TwoStageDetector:
    """Build the detector matching an eosgg state dict and load the weights.

    Args:
        state: eosgg ``OrientedRCNN`` or ``FasterRCNN`` state dict.

    Returns:
        The detector in eval mode.
    """
    config = infer_config(state)
    model: TwoStageDetector = (
        FasterRCNN(config) if isinstance(config, FasterRCNNConfig) else OrientedRCNN(config)
    )
    model.load_state_dict(state)
    return model.eval()


def infer_config(state: Mapping[str, torch.Tensor]) -> OrientedRCNNConfig | FasterRCNNConfig:
    """Read the architecture of a HOD-Net detector from its eosgg state dict.

    The box type, the Swin width, depths, heads and window, the FPN and RoI head widths and
    the number of classes come from tensor shapes; everything else (strides, RoI pooling,
    inference settings) keeps the HOD-Net defaults of :class:`OrientedRCNNConfig` or
    :class:`FasterRCNNConfig`.

    Args:
        state: eosgg ``OrientedRCNN`` or ``FasterRCNN`` state dict (e.g. from
            :func:`convert_oriented_rcnn`).

    Returns:
        The matching configuration.

    Raises:
        KeyError: If the state dict lacks a tensor the inference needs.
    """
    depths, heads = [], []
    backbone_keys = set(strip_prefix(state, "backbone."))
    stage = 0
    while f"features.{2 * stage + 1}.0.norm1.weight" in backbone_keys:
        prefix = f"backbone.features.{2 * stage + 1}."
        blocks = {int(k[len(prefix) :].split(".")[0]) for k in state if k.startswith(prefix)}
        depths.append(len(blocks))
        heads.append(int(state[prefix + "0.attn.relative_position_bias_table"].shape[1]))
        stage += 1
    if not depths:
        raise KeyError("no Swin stages in the state dict")
    table = state["backbone.features.1.0.attn.relative_position_bias_table"]
    backbone = SwinConfig(
        embed_dim=int(state["backbone.features.0.0.weight"].shape[0]),
        depths=tuple(depths),
        num_heads=tuple(heads),
        window_size=(round(table.shape[0] ** 0.5) + 1) // 2,
        patch_size=int(state["backbone.features.0.0.weight"].shape[-1]),
    )
    config_type = FasterRCNNConfig if box_type_of(state) == "hbb" else OrientedRCNNConfig
    return config_type(
        num_classes=int(state["roi_head.bbox_head.fc_cls.weight"].shape[0]) - 1,
        backbone=backbone,
        fpn_channels=int(state["neck.fpn.inner_blocks.0.0.weight"].shape[0]),
        roi_fc_channels=int(state["roi_head.bbox_head.shared_fcs.0.weight"].shape[0]),
    )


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
