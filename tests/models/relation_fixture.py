"""Shared access to the relation head fixture (``tests/fixtures/relation_parity_v1.pt``).

The fixture is written by ``scripts/legacy/dump_relation_fixtures.py components``: the legacy
``ROIRelationHead`` (semantic filter, PPG, RPCM) with tiny widths and random weights, run on 16
random boxes in PredCls and SGCls mode, with every intermediate result.
"""

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import torch

if TYPE_CHECKING:
    from eosgg.models.relation.rpcm import RPCMConfig

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "relation_parity_v1.pt"

MODES = ("predcls", "sgcls")

needs_fixture = pytest.mark.skipif(not FIXTURE.exists(), reason="relation fixture not present")


@cache
def load() -> dict[str, Any]:
    """The whole fixture, float16 tensors upcast to float32."""
    data: dict[str, Any] = torch.load(FIXTURE, weights_only=False)
    return data


def record(mode: str, key: str) -> Any:  # noqa: ANN401 (tensors, ints or state dicts)
    """One recorded value of a mode, e.g. ``record("sgcls", "pairs_final")``."""
    return load()[f"{mode}/{key}"]


def image_size() -> tuple[int, int]:
    """``(width, height)`` of the fixture image."""
    width, height = load()["meta/image_size"].tolist()
    return int(width), int(height)


def boxes() -> torch.Tensor:
    """``(16, 5)`` le90 boxes."""
    value: torch.Tensor = load()["boxes"]
    return value


def labels() -> torch.Tensor:
    """``(16,)`` object classes, from 1."""
    value: torch.Tensor = load()["labels"]
    return value


def ppg_state(mode: str) -> dict[str, torch.Tensor]:
    """The legacy PPG autoencoder weights of a mode (the real ``best_model_OBB.pth``)."""
    state: dict[str, torch.Tensor] = record(mode, "state")
    return {k[len("PPG.") :]: v.float() for k, v in state.items() if k.startswith("PPG.")}


def rpcm_config(mode: str) -> "RPCMConfig":
    """The fixture's tiny predictor widths for a mode."""
    from eosgg.models.relation.rpcm import RPCMConfig

    pool, hidden, embed, mlp, word = load()["meta/tiny"].tolist()
    return RPCMConfig(
        feature_dim=pool,
        hidden_dim=hidden,
        embed_dim=embed,
        word_dim=word,
        mlp_dim=mlp,
        gcn_steps=int(record(mode, "steps")),
    )


def predictor_state(mode: str) -> dict[str, torch.Tensor]:
    """The legacy ``predictor.`` weights of a mode, float32."""
    from eosgg.models.convert import strip_prefix

    state = {k: v.float() if v.is_floating_point() else v for k, v in record(mode, "state").items()}
    return strip_prefix(state, "predictor.")
