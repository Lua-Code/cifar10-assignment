from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm


def train_one_epoch(model, loader, criterion, optimizer, device) -> tuple:
    """Return (avg_loss, accuracy). model.train()
    zero_grad -> forward -> loss -> backward -> step"""
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Training", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple:
    """Return (avg_loss, accuracy). model.eval()"""
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Evaluating", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    avg_loss = total_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


def fit(
    model,
    train_loader,
    val_loader,
    epochs: int,
    lr: float,
    device,
    ckpt_path: str | None = None,
) -> dict:
    """Loop epochs, build criterion + optimizer, track history
    {train_loss, val_loss, train_acc, val_acc}, save best checkpoint by val acc"""
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    best_val_acc = 0.0

    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

        if ckpt_path is not None and val_acc > best_val_acc:
            best_val_acc = val_acc

            save_checkpoint(
                model, ckpt_path, extra={"epoch": epoch + 1, "val_acc": val_acc}
            )

    return history


def save_checkpoint(model, path: str, extra: dict | None = None) -> None:
    """Save state_dict (+ mean/std in extra so inference can reuse them)"""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "extra": extra if extra is not None else {},
    }

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(model, path: str, device) -> dict:
    """Load weights into model, return the extra dict"""
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    return checkpoint.get("extra", {})
