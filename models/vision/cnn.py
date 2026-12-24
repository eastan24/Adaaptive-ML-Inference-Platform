"""A small convolutional neural network for CIFAR-10 image classification.

Shapes (B = batch size, the number of images processed together):
    input  X        : B x 3 x 32 x 32   (RGB images, 32x32 pixels)
    output f_theta(X): B x 10           (one logit per CIFAR-10 class)

Architecture: three convolutional blocks, then a classifier.

    block 1:  3 -> 32 channels,   32x32 -> 16x16
    block 2: 32 -> 64 channels,   16x16 ->  8x8
    block 3: 64 -> 128 channels,   8x8  ->  4x4
    classifier: flatten (128*4*4 = 2048) -> dropout -> linear -> 10 logits

The serving system treats this model as a black box with a known input shape.
What matters for serving is that the *batch dimension B* can be any size. The
same weights process 1 image or 32 images, and that is what batching exploits.
"""

from __future__ import annotations

import torch
from torch import nn

# CIFAR-10 class names, in label-index order.
CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolutions, each followed by BatchNorm + ReLU, then 2x2 max-pool.

    - kernel_size=3, padding=1, stride=1 keeps the spatial size unchanged
      ("same" padding): out = (in + 2*1 - 3)/1 + 1 = in.
    - bias=False because BatchNorm immediately re-centers the activations,
      so a conv bias would be redundant.
    - BatchNorm: during training it normalizes using the batch's statistics. In
      eval mode it uses the running averages it collected during training. This
      is why serving code must call model.eval().
    - MaxPool2d(2) halves height and width, which cuts later computation by 4x.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class SimpleCNN(nn.Module):
    """Three conv blocks + a linear classifier. About 0.3M parameters."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),    # B x 32  x 16 x 16
            conv_block(32, 64),   # B x 64  x 8  x 8
            conv_block(64, 128),  # B x 128 x 4  x 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),             # B x 2048
            nn.Dropout(p=dropout),    # regularization; disabled in eval mode
            nn.Linear(128 * 4 * 4, num_classes),  # B x 10 (logits, no softmax)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns raw logits. Softmax is applied at serving time (to report
        # probabilities) and implicitly inside CrossEntropyLoss during training.
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# Registry so the runtime can build a model architecture from its name.
ARCHITECTURES = {
    "cnn": SimpleCNN,
}
