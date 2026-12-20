import importlib

import pytest

import eosgg

SUBPACKAGES: list[str] = [
    "eosgg.structures",
    "eosgg.ops",
    "eosgg.data",
    "eosgg.models",
    "eosgg.models.detectors",
    "eosgg.models.relation",
    "eosgg.engine",
    "eosgg.evaluation",
    "eosgg.cli",
]


def test_version_is_set() -> None:
    assert isinstance(eosgg.__version__, str)
    assert eosgg.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    assert importlib.import_module(name).__doc__


def test_no_openmmlab_dependencies() -> None:
    for forbidden in ("mmcv", "mmdet", "mmrotate", "apex"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(forbidden)
