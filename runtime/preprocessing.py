"""Turn raw request payloads into model-ready tensors.

Serving must preprocess inputs exactly as training did (same resize, same
normalization). Otherwise accuracy silently drops ("training/serving skew").
The normalization constants come from the checkpoint metadata, not from
hard-coded values, so they always match the model being served.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import torch
from PIL import Image


class ImagePreprocessor:
    def __init__(self, mean, std, size: int = 32) -> None:
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self.size = size

    @classmethod
    def from_metadata(cls, metadata: dict) -> "ImagePreprocessor":
        return cls(metadata["normalize_mean"], metadata["normalize_std"],
                   size=metadata.get("input_shape", [3, 32, 32])[-1])

    def from_pil(self, img: Image.Image) -> torch.Tensor:
        """PIL image -> normalized float tensor of shape 3 x size x size."""
        img = img.convert("RGB")
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0          # H x W x C in [0, 1]
        x = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # C x H x W
        return (x - self.mean) / self.std

    def from_png_bytes(self, data: bytes) -> torch.Tensor:
        return self.from_pil(Image.open(io.BytesIO(data)))

    def from_base64(self, b64: str) -> torch.Tensor:
        return self.from_png_bytes(base64.b64decode(b64, validate=True))


def pil_to_base64_png(img: Image.Image) -> str:
    """Helper for clients, tests and benchmarks: encode an image as a base64 PNG."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
