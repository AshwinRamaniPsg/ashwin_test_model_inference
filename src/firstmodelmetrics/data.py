"""Fashion-MNIST, split into clean and shifted sets, held as in-memory tensors.

Images are float tensors of shape (N, 1, 28, 28) in [0, 1]; labels are int64.
Normalization happens inside the model, so anything here can go straight in.
"""

import torch
import torch.nn.functional as F
from torchvision.datasets import FashionMNIST

from . import config


def _load(train: bool):
    ds = FashionMNIST(config.DATA_DIR, train=train, download=True)
    x = ds.data.float().div(255).unsqueeze(1)
    y = ds.targets.clone()
    return x, y


def apply_shift(x: torch.Tensor, seed: int) -> torch.Tensor:
    """Rotate each image and add sensor noise. Deterministic for a given seed."""
    g = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    lo, hi = config.SHIFT_ROTATION_DEG
    magnitude = torch.empty(n).uniform_(lo, hi, generator=g)
    sign = torch.randint(0, 2, (n,), generator=g) * 2 - 1
    angle = torch.deg2rad(magnitude * sign)

    # One 2x3 rotation matrix per image, applied in a single batched op.
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = angle.cos()
    theta[:, 0, 1] = -angle.sin()
    theta[:, 1, 0] = angle.sin()
    theta[:, 1, 1] = angle.cos()
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    rotated = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")

    noise = torch.randn(x.shape, generator=g) * config.SHIFT_NOISE_STD
    return (rotated + noise).clamp(0, 1)


def get_splits() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Return every split the project uses, keyed by name."""
    x, y = _load(train=True)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(config.SEED))
    sizes = [config.BASE_TRAIN_SIZE, config.BASE_VAL_SIZE, config.FT_TRAIN_SIZE, config.FT_VAL_SIZE]
    assert sum(sizes) == len(x), "split sizes must add up to the training set"
    i_train, i_val, i_ft_train, i_ft_val = torch.split(perm, sizes)

    x_test, y_test = _load(train=False)
    return {
        "base_train": (x[i_train], y[i_train]),
        "base_val": (x[i_val], y[i_val]),
        "ft_train": (apply_shift(x[i_ft_train], seed=1), y[i_ft_train]),
        "ft_val": (apply_shift(x[i_ft_val], seed=2), y[i_ft_val]),
        "test_clean": (x_test, y_test),
        "test_shifted": (apply_shift(x_test, seed=3), y_test),
    }


def batches(x, y, batch_size, shuffle=False, generator=None):
    """Yield (x, y) mini-batches straight from tensors."""
    n = len(x)
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        idx = order[i : i + batch_size]
        yield x[idx], y[idx]
