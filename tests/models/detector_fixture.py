"""Access to the legacy detector fixture written by scripts/legacy/dump_detector_fixtures.py."""

from functools import cache
from pathlib import Path
from typing import Any

import torch

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "detector_parity_v1.pt"
SAMPLE_STRIDE = 7919


@cache
def load() -> dict[str, Any]:
    """Load the fixture once per test session."""
    data: dict[str, Any] = torch.load(FIXTURE, weights_only=True)
    return data


def state_dict(component: str) -> dict[str, torch.Tensor]:
    """mmdet / mmrotate state dict of a component, upcast to float32."""
    raw: dict[str, torch.Tensor] = load()[f"{component}/state_dict"]
    return {k: v.float() if v.is_floating_point() else v for k, v in raw.items()}


def config(component: str) -> dict[str, Any]:
    """Legacy config dict used to build a component."""
    configs: dict[str, dict[str, Any]] = load()["meta/configs"]
    return configs[component]


def pixels_to_input(pixels: torch.Tensor) -> torch.Tensor:
    """Rebuild a network input exactly as the dump script did (2x nearest, (p - 128) / 32)."""
    up = pixels.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
    return (up.float() - 128.0) / 32.0


def assert_matches(actual: torch.Tensor, key: str, atol: float, rtol: float = 1e-4) -> None:
    """Compare a tensor with a fixture entry stored whole or as a strided sample."""
    data = load()
    if key in data:
        torch.testing.assert_close(actual, data[key], atol=atol, rtol=rtol)
        return
    shape = tuple(data[f"{key}/shape"].tolist())
    assert tuple(actual.shape) == shape, (tuple(actual.shape), shape)
    expected = data[f"{key}/values"]
    index = (torch.arange(len(expected), dtype=torch.int64) * SAMPLE_STRIDE) % actual.numel()
    torch.testing.assert_close(actual.flatten()[index], expected, atol=atol, rtol=rtol)
