"""Load a trained model from a versioned checkpoint, ready for serving.

Checkpoints live at:  <checkpoint_dir>/<model_name>/<model_version>.pt
Each one holds {"state_dict": weights, "metadata": {...}} (see models/vision/train.py).

Model *identity* is (name, version). Every request, cache key and metric
carries both, so that two versions can be served side by side and a rollback
is unambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from models.vision.cnn import ARCHITECTURES

DEFAULT_CHECKPOINT_DIR = Path("checkpoints")


@dataclass
class LoadedModel:
    name: str
    version: str
    module: nn.Module
    device: torch.device
    metadata: dict = field(default_factory=dict)


def resolve_device(requested: str = "cpu") -> torch.device:
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(requested)


def load_model(
    name: str,
    version: str,
    device: str = "cpu",
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
) -> LoadedModel:
    path = Path(checkpoint_dir) / name / f"{version}.pt"
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint for {name}:{version} at {path}")
    if name not in ARCHITECTURES:
        raise KeyError(f"unknown architecture {name!r}; known: {sorted(ARCHITECTURES)}")

    # weights_only=True refuses to unpickle arbitrary Python objects, so a
    # tampered checkpoint file can't execute code when it is loaded.
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    module = ARCHITECTURES[name]()
    module.load_state_dict(ckpt["state_dict"])

    dev = resolve_device(device)
    module.to(dev)
    # eval(): dropout off and BatchNorm uses its running statistics. Without
    # this, predictions would depend on the other images in the batch.
    module.eval()
    return LoadedModel(name=name, version=version, module=module, device=dev,
                       metadata=ckpt.get("metadata", {}))
