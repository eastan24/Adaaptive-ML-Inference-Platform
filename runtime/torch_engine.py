"""The execution engine: run a batch of inputs through a loaded model.

This is the single interface every scheduler calls. A FIFO server calls it with
batches of 1; a dynamic batcher calls it with whatever batch it formed. Keeping
it separate from the API and the scheduler means the "how to run the model"
code never changes when we experiment with "when to run the model".
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from runtime.model_loader import LoadedModel


@dataclass
class BatchResult:
    probabilities: torch.Tensor   # B x num_classes, on CPU
    labels: torch.Tensor          # B, on CPU
    execution_ms: float           # wall-clock time of the forward pass (incl. device sync)


class TorchEngine:
    def __init__(self, model: LoadedModel) -> None:
        self.model = model
        self.device = model.device

    def _sync(self) -> None:
        # GPU work is asynchronous: PyTorch queues kernels and returns at once.
        # To measure real execution time we must wait for the device to finish.
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    def predict(self, batch: torch.Tensor) -> BatchResult:
        """batch: B x C x H x W (already preprocessed). Returns per-item results."""
        if batch.dim() != 4:
            raise ValueError(f"expected a 4-D batch (B x C x H x W), got shape {tuple(batch.shape)}")
        # inference_mode(): no autograd graph is recorded and no gradients are
        # kept, so it uses less memory and less overhead than training. It does
        # NOT switch dropout or BatchNorm behavior; model.eval() (done by the
        # loader) handles that.
        with torch.inference_mode():
            x = batch.to(self.device, non_blocking=True)
            self._sync()
            t0 = time.perf_counter()
            logits = self.model.module(x)
            probs = torch.softmax(logits, dim=1)
            self._sync()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            probs = probs.cpu()
        return BatchResult(probabilities=probs, labels=probs.argmax(dim=1), execution_ms=elapsed_ms)

    def warmup(self, batch_sizes=(1, 8, 32), iterations: int = 3) -> None:
        """Run dummy batches so first-request costs (kernel selection, memory
        allocation, lazy initialization) aren't paid by real users or counted
        in benchmarks. A worker should report 'ready' only after this."""
        shape = self.model.metadata.get("input_shape", [3, 32, 32])
        for b in batch_sizes:
            dummy = torch.zeros(b, *shape)
            for _ in range(iterations):
                self.predict(dummy)
