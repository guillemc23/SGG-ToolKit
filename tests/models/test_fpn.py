"""Tests for the FPN neck, against the legacy mmdet FPN."""

import pytest
import torch
from tests.models import detector_fixture as fx

from eosgg.models.convert import convert_fpn
from eosgg.models.necks import FPN


def test_matches_mmdet() -> None:
    pyramid = fx.pyramid()
    assert len(pyramid) == 5
    for i, level in enumerate(pyramid):
        fx.assert_matches(level, f"fpn/out{i}", atol=1e-4)


def test_extra_level_is_strided_max_pool() -> None:
    fpn = FPN([4, 8], 6).eval()
    feats = [torch.randn(1, 4, 16, 20), torch.randn(1, 8, 7, 9)]
    with torch.no_grad():
        out = fpn(feats)
    assert [tuple(o.shape) for o in out] == [(1, 6, 16, 20), (1, 6, 7, 9), (1, 6, 4, 5)]
    torch.testing.assert_close(out[2], out[1][..., ::2, ::2])


def test_converter_rejects_extra_convs() -> None:
    with pytest.raises(KeyError, match="unexpected FPN key"):
        convert_fpn({"extra_convs.0.weight": torch.zeros(1)})
