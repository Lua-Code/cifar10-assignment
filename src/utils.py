import random

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def set_seed(seed: int = 42) -> None:
    """Seed random, numpy, torch (CPU + CUDA)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def plot_cv_accuracy(
    k_values: list, mean_accs: list, std_accs: list, save_path: str | None = None
) -> None:
    """k vs mean accuracy with error bars (plt.errorbar)"""
    plt.figure(figsize=(9, 5))

    plt.errorbar(
        k_values,
        mean_accs,
        yerr=std_accs,
        fmt="o-",
        capsize=5,
        linewidth=2,
        markersize=7,
    )

    plt.xlabel("Number of Neighbors (k)")
    plt.ylabel("Mean Accuracy")
    plt.title("Cross-Validation Accuracy vs k")
    plt.xticks(k_values)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def plot_training_curves(history: dict, save_path: str | None = None) -> None:
    """history keys: train_loss, val_loss, train_acc, val_acc. Two subplots"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Training Loss")
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss")
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Training Accuracy")
    axes[1].plot(epochs, history["val_acc"], label="Validation Accuracy")
    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "",
    save_path: str | None = None,
) -> None:
    """sklearn confusion_matrix + seaborn heatmap, labeled with CLASS_NAMES"""
    confusionMatrix = confusion_matrix(
        y_true, y_pred, labels=np.arange(len(CLASS_NAMES))
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        confusionMatrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title if title else "Confusion Matrix")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def show_predictions(
    images: list, preds: list, titles: list | None = None, save_path: str | None = None
) -> None:
    """Grid of images with predicted labels as titles"""
    if len(images) != len(preds):
        raise ValueError("images and preds must have the same length")

    if titles is not None and len(titles) != len(images):
        raise ValueError("titles and images must have the same length")

    if not images:
        raise ValueError("At least one image is required")

    num_images = len(images)
    cols = min(5, num_images)
    rows = (num_images + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))

    axes = np.array(axes).reshape(-1)

    for i, (image, pred) in enumerate(zip(images, preds)):
        image = (
            image.detach().cpu().numpy()
            if isinstance(image, torch.Tensor)
            else np.asarray(image)
        )

        if image.ndim == 3 and image.shape[0] in (1, 3):
            image = np.transpose(image, (1, 2, 0))

        if image.ndim == 3 and image.shape[-1] == 1:
            image = image.squeeze(-1)

        if image.dtype != np.uint8:
            image = np.clip(image, 0, 1)

        axes[i].imshow(image)
        axes[i].set_title(
            titles[i] if titles is not None else f"Predicted: {CLASS_NAMES[int(pred)]}"
        )
        axes[i].axis("off")

    for i in range(num_images, len(axes)):
        axes[i].axis("off")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)
