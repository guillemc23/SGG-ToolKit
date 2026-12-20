"""eosgg: scene graph generation for Earth Observation imagery.

The package provides oriented and horizontal object detection, pair pruning and
relationship prediction for large-size satellite images, implemented in plain
PyTorch and torchvision.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__: str = version("eosgg")
except PackageNotFoundError:  # pragma: no cover - only hit when running from a raw checkout
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
