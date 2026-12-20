"""Batching of scene-graph samples.

:func:`collate_sgg` is a superset of torchgeo's ``collate_fn_detection``: images are stacked
and every per-object or per-relation entry becomes a list with one tensor per sample (their
lengths differ). The keys shared with torchgeo (``image``, ``bbox_xyxy``, ``label``) have the
same layout, so models written for torchgeo detection batches can consume these batches.
"""

from collections.abc import Sequence
from typing import NotRequired, TypedDict, cast

import torch
from torchgeo.datasets.utils import Sample

__all__ = ["PER_SAMPLE_KEYS", "SceneGraphBatch", "collate_sgg"]

#: Keys whose tensors are stacked along a new batch dimension (fixed shape per sample).
STACKED_KEYS = ("image", "image_id", "window")
#: Keys kept as lists because their first dimension varies between samples.
PER_SAMPLE_KEYS = ("bbox_xyxy", "bbox", "bbox_xywha", "label", "relation", "truncated")


class SceneGraphBatch(TypedDict):
    """A collated batch of scene-graph samples.

    Attributes:
        image: ``(B, C, H, W)`` images.
        image_id: ``(B,)`` STAR image ids.
        window: ``(B, 4)`` tile windows (tile datasets only).
        bbox_xyxy: Per sample, ``(N_i, 4)`` horizontal boxes.
        bbox: Per sample, ``(N_i, 8)`` oriented-box corners.
        bbox_xywha: Per sample, ``(N_i, 5)`` le90 oriented boxes.
        label: Per sample, ``(N_i,)`` class indices.
        relation: Per sample, ``(R_i, 3)`` relations.
        truncated: Per sample, ``(N_i,)`` partial-object flags (tile datasets only).
    """

    image: torch.Tensor
    image_id: NotRequired[torch.Tensor]
    window: NotRequired[torch.Tensor]
    bbox_xyxy: NotRequired[list[torch.Tensor]]
    bbox: NotRequired[list[torch.Tensor]]
    bbox_xywha: NotRequired[list[torch.Tensor]]
    label: NotRequired[list[torch.Tensor]]
    relation: NotRequired[list[torch.Tensor]]
    truncated: NotRequired[list[torch.Tensor]]


def collate_sgg(batch: Sequence[Sample]) -> SceneGraphBatch:
    """Collate scene-graph samples into a batch.

    Keys missing from the first sample are left out of the batch; keys other than the known
    ones are ignored.

    Args:
        batch: Samples from :class:`~eosgg.data.star.STAR` or
            :class:`~eosgg.data.star.STARTiles`.

    Returns:
        The batch: stacked ``image`` (and ``image_id``, ``window``), lists for the rest.

    Raises:
        ValueError: If the batch is empty, a sample has no image, or images differ in shape
            (use ``batch_size=1`` for whole images of different sizes).
    """
    if not batch:
        raise ValueError("cannot collate an empty batch")
    if any("image" not in sample for sample in batch):
        raise ValueError("every sample needs an 'image' to be collated")
    shapes = {tuple(sample["image"].shape) for sample in batch}
    if len(shapes) > 1:
        raise ValueError(
            f"images have different shapes {sorted(shapes)}; use tiles or batch_size=1"
        )
    first = batch[0]
    collated: dict[str, torch.Tensor | list[torch.Tensor]] = {}
    for key in STACKED_KEYS:
        if key in first:
            collated[key] = torch.stack([sample[key] for sample in batch])
    for key in PER_SAMPLE_KEYS:
        if key in first:
            collated[key] = [sample[key] for sample in batch]
    # The keys and value types above are exactly those declared by SceneGraphBatch.
    return cast(SceneGraphBatch, collated)
