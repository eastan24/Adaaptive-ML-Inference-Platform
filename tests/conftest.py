"""Shared fixtures. Tests use a randomly initialized model so they don't depend on
a trained checkpoint (or the CIFAR-10 download) being present."""

import pytest
import torch

from models.vision.cnn import CIFAR10_CLASSES, SimpleCNN
from runtime.model_loader import LoadedModel


@pytest.fixture
def random_model() -> LoadedModel:
    torch.manual_seed(0)
    module = SimpleCNN().eval()
    return LoadedModel(
        name="cnn", version="test", module=module, device=torch.device("cpu"),
        metadata={
            "classes": list(CIFAR10_CLASSES),
            "input_shape": [3, 32, 32],
            "normalize_mean": [0.4914, 0.4822, 0.4465],
            "normalize_std": [0.2470, 0.2435, 0.2616],
        },
    )
