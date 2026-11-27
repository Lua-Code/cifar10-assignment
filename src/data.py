import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset


def load_cifar10(root: str = "../data") -> tuple:
    """Return (X_train, y_train, X_test, y_test) as numpy arrays.
    X: (N, 32, 32, 3) uint8 -> convert to float32. y: (N,) int"""

    dataset = load_dataset("uoft-cs/cifar10", cache_dir=root)

    def convert_split(split):
        X = np.stack(
            [np.asarray(image.convert("RGB"), dtype=np.uint8) for image in split["img"]]
        )

        y = np.asarray(split["label"], dtype=np.int64)

        return X, y

    X_train, y_train = convert_split(dataset["train"])
    X_test, y_test = convert_split(dataset["test"])

    return X_train, y_train, X_test, y_test


def split_train_val(
    X: np.ndarray, y: np.ndarray, val_size: int = 5000, seed: int = 42
) -> tuple:
    """Return (X_tr, y_tr, X_val, y_val). Shuffle with a seeded permutation"""
    if len(X) != len(y):
        raise ValueError("length of X must be equal to y")

    if not 0 < val_size < len(X):
        raise ValueError("Invalid Validation Size :(")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))

    train_indices = indices[val_size:]
    val_indices = indices[:val_size]

    return (X[train_indices], y[train_indices], X[val_indices], y[val_indices])


def compute_mean_std(X_train: np.ndarray) -> tuple:
    """Per-channel mean and std, TRAIN ONLY. Return two arrays of shape (3,)"""
    if X_train.ndim != 4 or X_train.shape[-1] != 3:
        raise ValueError("Expected images with shape (N, H, W, 3)")

    X_scaled = X_train.astype(np.float32) / 255.0

    mean = np.mean(X_scaled, axis=(0, 1, 2))
    std = np.std(X_scaled, axis=(0, 1, 2))

    return mean, std


def normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(X/255 - mean) / std. Decide: scale to [0,1] before computing stats, and stay consistent"""
    if np.any(std <= 0):
        raise ValueError("STD must be postibe bub")

    X_scaled = X.astype(np.float32) / 255.0

    return (X_scaled - mean) / std


def flatten_images(X: np.ndarray) -> np.ndarray:
    """(N, 32, 32, 3) -> (N, 3072)."""
    if X.ndim != 4:
        raise ValueError("X must be 4 dimenstional ;3")

    return X.reshape(X.shape[0], -1)


def subsample(X: np.ndarray, y: np.ndarray, n: int, seed: int = 42) -> tuple:
    """Random subset of n samples (for k-NN speed)"""
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of samples")

    if not 0 < n <= len(X):
        raise ValueError("Invalid sample size")

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(X), size=n, replace=False)

    return X[indices], y[indices]


def get_dataloaders(
    X_tr, y_tr, X_val, y_val, X_te, y_te, batch_size: int = 128
) -> tuple:
    """Convert to tensors in (N, 3, 32, 32) (permute!), wrap in TensorDataset,
    return (train_loader, val_loader, test_loader). Shuffle train only"""

    def create_dataset(X, y):
        X_tensor = torch.from_numpy(
            np.ascontiguousarray(X.transpose(0, 3, 1, 2))
        ).float()

        y_tensor = torch.as_tensor(y, dtype=torch.long)

        return TensorDataset(X_tensor, y_tensor)

    train_dataset = create_dataset(X_tr, y_tr)
    val_dataset = create_dataset(X_val, y_val)
    test_dataset = create_dataset(X_te, y_te)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
