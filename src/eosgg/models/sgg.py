"""Scene graph generation on whole STAR images (PredCls, SGCls and SGDet).

:class:`SceneGraphGenerator` pairs one HOD-Net branch (Swin-L Oriented R-CNN, the legacy
``RotatedTwoStageDetector_Mul`` branch 0) with a :class:`~eosgg.models.relation.head.RelationHead`.
Like the legacy test pipeline (``configs/RSOBB/STAR_obb_predcls_sgcls.py``), it rescales the
image so its long side is 1024 pixels (bilinear, keeping the aspect ratio), normalises it, pads
it to a multiple of 32, and scales the boxes with it. Relations are predicted on that input and
the boxes are returned in the original image pixels.

In SGDet the boxes come from the whole HOD-Net (both branches) run on the full-resolution
image padded to a multiple of 32, as ``RotatedTwoStageDetector_Mul.batch`` does; the
detections passed on are chosen by :func:`~eosgg.models.relation.objects.select_detections`.

The published RPCM checkpoints (``LOBB_RPCM_PredCls.pth``, ``LOBB_RPCM_SGCls.pth``,
``LOBB_RPCM_SGDet.pth``) hold the whole HOD-Net and the relation head;
:func:`load_rpcm_checkpoint` converts them and :func:`save_sgg` / :func:`load_sgg` store the
result as a self-contained eosgg checkpoint.
"""

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from eosgg.models.convert import (
    build_detector,
    convert_oriented_rcnn,
    convert_relation_head,
    load_mmdet_checkpoint,
    strip_prefix,
)
from eosgg.models.detectors.hodnet import HODNet
from eosgg.models.detectors.oriented_rcnn import OrientedRCNN
from eosgg.models.detectors.roi_head import Detections
from eosgg.models.relation.head import (
    RelationHead,
    RelationHeadConfig,
    SceneGraph,
    build_scene_graph,
)
from eosgg.models.relation.objects import select_detections
from eosgg.models.relation.rpcm import RPCMConfig, Task
from eosgg.ops.resize import resize_bilinear_u8

__all__ = [
    "EOSGG_SGG_FORMAT",
    "SceneGraphGenerator",
    "load_rpcm_checkpoint",
    "load_sgg",
    "rescale",
    "save_sgg",
]

# Format tag of the checkpoints written by save_sgg.
EOSGG_SGG_FORMAT = "eosgg-sgg-v1"


def rescale(
    image: torch.Tensor, boxes: torch.Tensor, scale: int = 1024
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rescale an image so its long side is ``scale``, and its boxes with it.

    Follows mmcv's ``imrescale`` (``keep_ratio``) and mmrotate's ``RResize``: the new size is
    rounded per axis, the image is resized with OpenCV's uint8 bilinear arithmetic
    (:func:`eosgg.ops.resize.resize_bilinear_u8`), box centres scale per axis and box sides by
    the geometric mean of the two factors (float32).

    Args:
        image: ``(3, H, W)`` RGB pixels in ``[0, 255]``.
        boxes: ``(N, 5)`` le90 boxes in image pixels.
        scale: Target length of the long side.

    Returns:
        ``(image, boxes)``: the ``(3, H', W')`` float32 image and the ``(N, 5)`` float32 boxes.
    """
    height, width = int(image.shape[-2]), int(image.shape[-1])
    factor = min(scale / max(height, width), scale / min(height, width))
    new_w, new_h = int(width * factor + 0.5), int(height * factor + 0.5)
    resized = resize_bilinear_u8(image, (new_h, new_w)).float()
    w_scale = torch.tensor(new_w / width, dtype=torch.float32)
    h_scale = torch.tensor(new_h / height, dtype=torch.float32)
    side = torch.sqrt(w_scale * h_scale)
    boxes = boxes.float()
    scaled = torch.stack(
        (
            boxes[:, 0] * w_scale,
            boxes[:, 1] * h_scale,
            boxes[:, 2] * side,
            boxes[:, 3] * side,
            boxes[:, 4],
        ),
        dim=1,
    )
    return resized, scaled


class SceneGraphGenerator(nn.Module):
    """Detector features plus relation head: an image and its boxes in, a scene graph out.

    Args:
        detector: Oriented R-CNN (HOD-Net branch 0) whose backbone, neck and RoI head are used.
        relation: Relation head.
        image_scale: Long side of the network input (legacy: 1024).
        coarse: HOD-Net branch ``_d2``; with ``detector`` it forms the SGDet object detector.
        size_divisor: Padding multiple of the full-resolution SGDet detector input.
    """

    def __init__(
        self,
        detector: OrientedRCNN,
        relation: RelationHead,
        image_scale: int = 1024,
        coarse: OrientedRCNN | None = None,
        size_divisor: int = 32,
    ) -> None:
        """Store the parts.

        Args:
            detector: Oriented R-CNN.
            relation: Relation head.
            image_scale: Long side of the network input.
            coarse: Second HOD-Net branch (SGDet).
            size_divisor: Padding multiple of the SGDet detector input.
        """
        super().__init__()
        self.detector = detector
        self.relation = relation
        self.image_scale = image_scale
        self.coarse = coarse
        self.size_divisor = size_divisor

    @property
    def task(self) -> Task:
        """The relation head's task.

        Returns:
            ``"predcls"``, ``"sgcls"`` or ``"sgdet"``.
        """
        return self.relation.config.task

    @torch.no_grad()
    def detect(self, image: torch.Tensor) -> Detections:
        """Detect the SGDet objects of an image with the whole HOD-Net.

        Args:
            image: ``(3, H, W)`` RGB pixels in ``[0, 255]``.

        Returns:
            The detections the relation head receives (see
            :func:`~eosgg.models.relation.objects.select_detections`), in image pixels.

        Raises:
            ValueError: If the model has no second HOD-Net branch.
        """
        if self.coarse is None:
            raise ValueError("SGDet needs both HOD-Net branches (load an SGDet checkpoint)")
        device = self.detector.pixel_mean.device
        hodnet = HODNet(self.detector, self.coarse)
        found = hodnet.detect(image.to(device), size_divisor=self.size_divisor)
        return select_detections(found)

    def prepare(
        self, image: torch.Tensor, boxes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        """Build the network input (rescale, normalise, pad) and scale the boxes.

        Args:
            image: ``(3, H, W)`` RGB pixels in ``[0, 255]``.
            boxes: ``(N, 5)`` le90 boxes in image pixels.

        Returns:
            ``(batch, boxes, image_size)``: the ``(1, 3, H', W')`` normalised, padded input
            on the model's device, the boxes in input pixels, and the padded
            ``(width, height)``.
        """
        device = self.detector.pixel_mean.device
        resized, scaled = rescale(image.to(device), boxes.to(device), self.image_scale)
        batch, _ = self.detector.preprocess([resized])
        return batch, scaled, (int(batch.shape[-1]), int(batch.shape[-2]))

    @torch.no_grad()
    def predict_input(
        self,
        batch: torch.Tensor,
        boxes: torch.Tensor,
        image_size: tuple[int, int],
        labels: torch.Tensor | None = None,
        filter_labels: torch.Tensor | None = None,
        logits: torch.Tensor | None = None,
        nms_boxes: torch.Tensor | None = None,
    ) -> SceneGraph:
        """Predict a scene graph from a prepared input (see :meth:`prepare`).

        Args:
            batch: ``(1, 3, H, W)`` normalised, padded input.
            boxes: ``(N, 5)`` le90 boxes in input pixels.
            image_size: Padded ``(width, height)``.
            labels: ``(N,)`` object classes, from 1 (required for PredCls).
            filter_labels: Classes the pair filters read (see :meth:`RelationHead.forward`).
            logits: ``(N, C + 1)`` detector class logits (required for SGDet).
            nms_boxes: ``(N, 5)`` boxes of the SGDet class NMS (the detections in image
                pixels).

        Returns:
            The scene graph, boxes in input pixels.
        """
        features = self.detector.features(batch)
        graph: SceneGraph = self.relation(
            features,
            self.detector.roi_head,
            boxes,
            image_size,
            labels,
            filter_labels,
            logits=logits,
            nms_boxes=nms_boxes,
        )
        return graph

    @torch.no_grad()
    def forward(
        self,
        image: torch.Tensor,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        filter_labels: torch.Tensor | None = None,
    ) -> SceneGraph:
        """Predict the scene graph of one image.

        Args:
            image: ``(3, H, W)`` RGB pixels in ``[0, 255]``.
            boxes: ``(N, 5)`` le90 object boxes in image pixels (required for PredCls and
                SGCls; SGDet detects its own).
            labels: ``(N,)`` object classes, from 1 (required for PredCls).
            filter_labels: Classes the semantic filter and PPG read; the legacy SGCls
                evaluation passes the ground truth.

        Returns:
            The scene graph, with the given or detected boxes (image pixels).

        Raises:
            ValueError: If ``boxes`` is missing in PredCls or SGCls.
        """
        if self.task == "sgdet":
            return self._forward_sgdet(image, filter_labels)
        if boxes is None:
            raise ValueError(f"{self.task} needs the object boxes")
        batch, scaled, size = self.prepare(image, boxes)
        device = batch.device
        graph = self.predict_input(
            batch,
            scaled,
            size,
            None if labels is None else labels.to(device),
            None if filter_labels is None else filter_labels.to(device),
        )
        graph.boxes = boxes.to(device)
        return graph

    def _forward_sgdet(self, image: torch.Tensor, filter_labels: torch.Tensor | None) -> SceneGraph:
        """Detect the objects, then predict the scene graph on the 1024-pixel input.

        Args:
            image: ``(3, H, W)`` RGB pixels in ``[0, 255]``.
            filter_labels: Classes the pair filters read, one per selected detection.

        Returns:
            The scene graph of the selected detections (image pixels).
        """
        found = self.detect(image)
        batch, scaled, size = self.prepare(image, found.boxes)
        if len(found) == 0:
            empty = found.boxes.new_zeros(0, self.relation.config.rpcm.num_predicates + 1)
            pairs = torch.zeros(0, 2, dtype=torch.int64, device=batch.device)
            return build_scene_graph(found.boxes, found.class_logits, empty, pairs)
        graph = self.predict_input(
            batch,
            scaled,
            size,
            filter_labels=None if filter_labels is None else filter_labels.to(batch.device),
            logits=found.class_logits,
            nms_boxes=found.boxes,
        )
        graph.boxes = found.boxes
        return graph


def load_rpcm_checkpoint(
    path: Path,
    task: Task,
    allowed_pairs: torch.Tensor,
    class_names: Sequence[str] | None = None,
) -> SceneGraphGenerator:
    """Build a scene graph generator from a published RPCM checkpoint.

    Args:
        path: ``LOBB_RPCM_PredCls.pth``, ``LOBB_RPCM_SGCls.pth`` or ``LOBB_RPCM_SGDet.pth``
            (mmrotate format).
        task: Task the checkpoint was trained for (sets the graph steps and pair filtering,
            see :meth:`RelationHeadConfig.for_task`; SGDet also keeps HOD-Net's second
            branch).
        allowed_pairs: ``(C + 1, C + 1)`` allowed class pairs of the semantic filter.
        class_names: eosgg class names ``1 .. C``. The relation weights are indexed in the
            checkpoint's class order, so the names must match ``meta["CLASSES"]`` in order.

    Returns:
        The model in eval mode, on the CPU.

    Raises:
        ValueError: If ``class_names`` differs from the checkpoint classes.
    """
    state, meta = load_mmdet_checkpoint(path)
    checkpoint_classes = list(meta.get("CLASSES", ()))
    if class_names is not None and checkpoint_classes and list(class_names) != checkpoint_classes:
        raise ValueError("class_names must equal the checkpoint classes, in the same order")
    detector = _oriented(convert_oriented_rcnn(state, ""))
    relation_state = convert_relation_head(
        strip_prefix(state, "roi_heads.relation."), allowed_pairs
    )
    config = _relation_config(relation_state, detector.config.fpn_channels).for_task(task)
    relation = RelationHead(config, allowed_pairs)
    relation.load_state_dict(relation_state)
    coarse = None
    if task == "sgdet":
        coarse = _oriented(convert_oriented_rcnn(state, "_d2"))
    return SceneGraphGenerator(detector, relation, coarse=coarse).eval()


def _oriented(state: dict[str, torch.Tensor]) -> OrientedRCNN:
    """Build an oriented detector branch from its eosgg state dict.

    Args:
        state: eosgg detector state dict.

    Returns:
        The detector in eval mode.

    Raises:
        ValueError: If the state dict is a horizontal-box detector.
    """
    detector = build_detector(state)
    if not isinstance(detector, OrientedRCNN):
        raise ValueError("scene graphs with horizontal-box detectors are not supported yet")
    return detector


def _relation_config(state: dict[str, torch.Tensor], roi_channels: int) -> RelationHeadConfig:
    """Read the relation head widths from its converted state dict.

    Args:
        state: :class:`RelationHead` state dict.
        roi_channels: Channels of the detector's pyramid levels.

    Returns:
        The configuration (task and graph steps left at their defaults).
    """
    rpcm = RPCMConfig(
        num_classes=int(state["predictor.obj_embed.weight"].shape[0]) - 1,
        num_predicates=int(state["predictor.rel_embed.weight"].shape[0]) - 1,
        feature_dim=int(state["predictor.post_emb.weight"].shape[1]),
        hidden_dim=int(state["predictor.out_obj.weight"].shape[1]),
        embed_dim=int(
            state["predictor.pairwise_feature_extractor.obj_embed_on_pred_label.weight"].shape[1]
        ),
        word_dim=int(state["predictor.obj_embed.weight"].shape[1]),
        mlp_dim=int(state["predictor.post_emb.weight"].shape[0]) // 2,
    )
    return RelationHeadConfig(rpcm=rpcm, roi_channels=roi_channels)


def save_sgg(
    model: SceneGraphGenerator,
    path: Path,
    class_names: Sequence[str],
    predicate_names: Sequence[str],
) -> None:
    """Write a self-contained eosgg scene graph checkpoint.

    Args:
        model: Model to save.
        path: Output file (parent folders are created).
        class_names: Object class names ``1 .. C``.
        predicate_names: Predicate names ``1 .. R``.

    Raises:
        ValueError: If the name counts differ from the model's classes or predicates.
    """
    rpcm = model.relation.config.rpcm
    if len(class_names) != rpcm.num_classes or len(predicate_names) != rpcm.num_predicates:
        raise ValueError(
            f"expected {rpcm.num_classes} class and {rpcm.num_predicates} predicate names, got "
            f"{len(class_names)} and {len(predicate_names)}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": EOSGG_SGG_FORMAT,
            "classes": list(class_names),
            "predicates": list(predicate_names),
            "image_scale": model.image_scale,
            "relation_config": asdict(model.relation.config),
            "detector": model.detector.state_dict(),
            "relation": model.relation.state_dict(),
            **({} if model.coarse is None else {"coarse": model.coarse.state_dict()}),
            "size_divisor": model.size_divisor,
        },
        path,
    )


def load_sgg(path: Path) -> tuple[SceneGraphGenerator, list[str], list[str]]:
    """Read a checkpoint written by :func:`save_sgg`.

    Args:
        path: eosgg scene graph checkpoint.

    Returns:
        ``(model, class names 1 .. C, predicate names 1 .. R)``; the model is in eval mode, on
        the CPU.

    Raises:
        ValueError: If the file is not an eosgg scene graph checkpoint.
    """
    checkpoint: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("format") != EOSGG_SGG_FORMAT:
        raise ValueError(f"{path} is not an eosgg scene graph checkpoint ({EOSGG_SGG_FORMAT})")
    stored = dict(checkpoint["relation_config"])
    config = RelationHeadConfig(**{**stored, "rpcm": RPCMConfig(**stored["rpcm"])})
    detector = _oriented(checkpoint["detector"])
    relation = RelationHead(config, checkpoint["relation"]["semantic_filter.allowed"])
    relation.load_state_dict(checkpoint["relation"])
    coarse = None
    if "coarse" in checkpoint:
        coarse = _oriented(checkpoint["coarse"])
    model = SceneGraphGenerator(
        detector,
        relation,
        int(checkpoint["image_scale"]),
        coarse=coarse,
        size_divisor=int(checkpoint.get("size_divisor", 32)),
    ).eval()
    return model, list(checkpoint["classes"]), list(checkpoint["predicates"])
