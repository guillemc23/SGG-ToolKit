"""Tests for the Swin backbone, against the legacy mmdet SwinTransformer."""

import pytest
import torch
from tests.models import detector_fixture as fx
from torchvision.models import swin_t

from eosgg.models.backbones import SwinBackbone, SwinConfig, swin_large
from eosgg.models.backbones.swin import window_attention
from eosgg.models.convert import convert_swin, relative_position_index


def _tiny() -> SwinBackbone:
    cfg = fx.config("swin")
    backbone = SwinBackbone(
        SwinConfig(
            embed_dim=cfg["embed_dims"],
            depths=tuple(cfg["depths"]),
            num_heads=tuple(cfg["num_heads"]),
            window_size=cfg["window_size"],
            drop_path_rate=0.0,
        )
    )
    backbone.load_state_dict(convert_swin(fx.state_dict("swin")))
    return backbone.eval()


@pytest.mark.parametrize("tag", ["main", "small"])
def test_matches_mmdet(tag: str) -> None:
    backbone = _tiny()
    with torch.no_grad():
        outputs = backbone(fx.pixels_to_input(fx.load()[f"swin/{tag}/pixels"]))
    assert len(outputs) == 4
    for i, out in enumerate(outputs):
        fx.assert_matches(out, f"swin/{tag}/out{i}", atol=1e-4)


def test_converter_covers_every_parameter() -> None:
    converted = convert_swin(fx.state_dict("swin"))
    expected = set(_tiny().state_dict())
    assert set(converted) == expected


def test_converter_rejects_unknown_keys() -> None:
    with pytest.raises(KeyError, match="unexpected Swin key"):
        convert_swin({"head.fc.weight": torch.zeros(1)})


def test_relative_position_index_matches_torchvision() -> None:
    reference = swin_t().features[1][0].attn.relative_position_index
    torch.testing.assert_close(relative_position_index(7), reference)


def test_window_attention_equals_torchvision_when_maps_span_windows() -> None:
    torch.manual_seed(0)
    block = swin_t().features[1][1].eval()  # shifted block
    attn = block.attn
    x = torch.randn(2, 21, 28, 96)
    with torch.no_grad():
        reference = attn(x)
        ours = window_attention(
            x, attn.qkv, attn.proj, attn.get_relative_position_bias(), 7, attn.num_heads, 3
        )
    torch.testing.assert_close(ours, reference, atol=1e-5, rtol=1e-5)


def test_torchvision_weights_load() -> None:
    reference = swin_t().state_dict()
    backbone = SwinBackbone(SwinConfig(embed_dim=96, depths=(2, 2, 6, 2), num_heads=(3, 6, 12, 24)))
    missing, unexpected = backbone.load_state_dict(reference, strict=False)
    assert all(k.startswith("norms.") for k in missing)
    assert set(unexpected) == {"norm.weight", "norm.bias", "head.weight", "head.bias"}


def test_output_shapes_with_unpadded_input() -> None:
    backbone = SwinBackbone(SwinConfig(embed_dim=8, depths=(1, 1, 1, 1), num_heads=(1, 1, 1, 1)))
    outputs = backbone.eval()(torch.randn(1, 3, 70, 45))
    assert [tuple(o.shape) for o in outputs] == [
        (1, 8, 18, 12),
        (1, 16, 9, 6),
        (1, 32, 5, 3),
        (1, 64, 3, 2),
    ]


def test_checkpointing_gives_same_gradients() -> None:
    torch.manual_seed(0)
    cfg = SwinConfig(embed_dim=8, depths=(2, 2, 2, 2), num_heads=(1, 2, 4, 8), drop_path_rate=0.0)
    plain = SwinBackbone(cfg).train()
    ckpt = SwinBackbone(SwinConfig(**{**cfg.__dict__, "use_checkpoint": True})).train()
    ckpt.load_state_dict(plain.state_dict())
    images = torch.randn(1, 3, 64, 64, requires_grad=True)
    torch.stack([o.sum() for o in plain(images)]).sum().backward()
    assert images.grad is not None
    grad_plain = images.grad.clone()
    images.grad = None
    torch.stack([o.sum() for o in ckpt(images)]).sum().backward()
    torch.testing.assert_close(images.grad, grad_plain)


def test_swin_large_shape() -> None:
    backbone = swin_large()
    assert backbone.out_channels == (192, 384, 768, 1536)
    assert sum(p.numel() for p in backbone.parameters()) == pytest.approx(195e6, rel=0.02)
