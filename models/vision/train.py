"""Train SimpleCNN on CIFAR-10 and save a versioned checkpoint.

Usage:
    python -m models.vision.train                 # defaults
    python -m models.vision.train --epochs 20 --version v1

Data split:
    50,000 official training images -> 45,000 train + 5,000 validation
    10,000 official test images     -> held out, evaluated once at the end

The checkpoint stores weights *and* metadata (normalization stats, accuracy,
versions). The serving runtime needs that metadata to preprocess requests
exactly as the training data was preprocessed.
"""

from __future__ import annotations

import argparse
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.vision.cnn import ARCHITECTURES, CIFAR10_CLASSES, count_parameters

# Per-channel mean/std of the CIFAR-10 training set (standard published values).
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Apple-silicon GPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_loaders(data_dir: Path, batch_size: int, seed: int):
    normalize = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    # Data augmentation (training only): random 32x32 crops from a zero-padded
    # 40x40 image, plus random horizontal flips. This makes the model robust
    # to small shifts and mirror images, and reduces overfitting.
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = transforms.Compose([transforms.ToTensor(), normalize])

    # Two views of the same 50k images: one augmented (for training), one not
    # (for validation). A fixed seed makes the 45k/5k split reproducible.
    train_full = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    val_full = datasets.CIFAR10(data_dir, train=True, download=False, transform=eval_tf)
    test_set = datasets.CIFAR10(data_dir, train=False, download=True, transform=eval_tf)

    perm = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(seed))
    val_idx, train_idx = perm[:5000].tolist(), perm[5000:].tolist()

    kw = dict(batch_size=batch_size, num_workers=2, persistent_workers=True)
    return (
        DataLoader(Subset(train_full, train_idx), shuffle=True, **kw),
        DataLoader(Subset(val_full, val_idx), shuffle=False, **kw),
        DataLoader(test_set, shuffle=False, **kw),
    )


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Accuracy in eval mode: dropout off, BatchNorm uses running statistics."""
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(dim=1) == y).sum().item()
        total += y.numel()
    return correct / total


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device) -> float:
    model.train()  # dropout on, BatchNorm uses batch statistics
    running, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)   # softmax + categorical cross-entropy
        loss.backward()               # backpropagation via autograd
        optimizer.step()              # SGD with momentum update
        scheduler.step()              # learning-rate schedule, per batch
        running += loss.item() * y.numel()
        n += y.numel()
    return running / n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="cnn", choices=sorted(ARCHITECTURES))
    p.add_argument("--version", default="v1")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=5, help="early-stopping patience (epochs)")
    p.add_argument("--device", default="auto")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    train_loader, val_loader, test_loader = build_loaders(args.data_dir, args.batch_size, args.seed)

    model = ARCHITECTURES[args.model]().to(device)
    print(f"model={args.model} params={count_parameters(model):,} device={device}")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    # One-cycle schedule: warm the learning rate up, then anneal it down.
    # It usually reaches good accuracy in few epochs.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader))

    # Early stopping: keep the best-on-validation weights; stop if validation
    # accuracy hasn't improved for `patience` epochs.
    best_acc, best_state, best_epoch, stale = -1.0, None, 0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device)
        val_acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch:2d}  loss {train_loss:.4f}  val_acc {val_acc:.4f}  ({time.time() - t0:.1f}s)")
        if val_acc > best_acc:
            best_acc, best_epoch, stale = val_acc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    test_acc = evaluate(model, test_loader, device)
    print(f"best val_acc {best_acc:.4f} (epoch {best_epoch})  test_acc {test_acc:.4f}  "
          f"total {time.time() - start:.0f}s")

    out = args.out_dir / args.model / f"{args.version}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "metadata": {
            "model_name": args.model,
            "model_version": args.version,
            "classes": list(CIFAR10_CLASSES),
            "input_shape": [3, 32, 32],
            "normalize_mean": list(CIFAR10_MEAN),
            "normalize_std": list(CIFAR10_STD),
            "num_parameters": count_parameters(model),
            "val_accuracy": best_acc,
            "test_accuracy": test_acc,
            "best_epoch": best_epoch,
            "train_args": {k: str(v) for k, v in vars(args).items()},
            # str(): torch.__version__ is a TorchVersion object, which the
            # safe (weights_only) loader refuses to unpickle.
            "torch_version": str(torch.__version__),
            "trained_on": f"{platform.platform()} / {device}",
        },
    }, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
