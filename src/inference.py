import numpy as np
import torch
from PIL import Image
from torchvision import transforms


def load_image(path: str) -> Image.Image:
    """Image.open(...).convert("RGB")"""
    return Image.open(path).convert("RGB")


def preprocess_image(img: Image.Image, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Resize to 32x32, to float array, SAME scaling/normalization as training
    Return (32, 32, 3)."""
    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean.tolist(), std=std.tolist()),
        ]
    )

    img_tensor = transform(img)

    return img_tensor.permute(1, 2, 0).numpy()


def predict_knn(knn, img_array: np.ndarray, k: int | None = None) -> int:
    """Flatten to (1, 3072), knn.predict, return class inde"""
    img_array = img_array.reshape(1, -1)

    if k is not None:
        knn.k = k

    prediction = knn.predict(img_array)

    return int(prediction[0])


def predict_nn(model, img_array: np.ndarray, device) -> tuple:
    """Permute to (1, 3, 32, 32), tensor, no_grad, softmax.
    Return (class_index, confidence)"""
    model.eval()

    img_tensor = torch.from_numpy(img_array)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)
    img_tensor = img_tensor.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, prediction = torch.max(probabilities, dim=1)

    return int(prediction.item()), float(confidence.item())


def compare_predictions(paths: list, knn, model, mean, std, device) -> list:
    """For each image: load, preprocess, run both models.
    Return list of dicts {path, knn_pred, nn_pred, nn_conf}"""
    results = []

    for path in paths:
        img = load_image(path)
        img_array = preprocess_image(img, mean, std)

        knn_pred = predict_knn(knn, img_array)
        nn_pred, nn_conf = predict_nn(model, img_array, device)

        results.append(
            {"path": path, "knn_pred": knn_pred, "nn_pred": nn_pred, "nn_conf": nn_conf}
        )

    return results
