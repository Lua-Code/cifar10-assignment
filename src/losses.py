import numpy as np


def svm_hinge_loss(scores: np.ndarray, y: np.ndarray, delta: float = 1.0) -> float:
    """scores (N, C), y (N,). Mean over samples of sum_{j != y_i} max(0, s_j - s_yi + delta)"""
    num_samples = scores.shape[0]

    correct_scores = scores[np.arange(num_samples), y]
    margins = np.maximum(0, scores - correct_scores[:, np.newaxis] + delta)

    margins[np.arange(num_samples), y] = 0

    return float(np.mean(np.sum(margins, axis=1)))


def softmax(scores: np.ndarray) -> np.ndarray:
    """Row-wise probabilities. Subtract the row max first"""
    shifted_scores = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted_scores)

    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def cross_entropy_loss(scores: np.ndarray, y: np.ndarray) -> float:
    """Mean of -log(p[y_i]). Avoid log(0)"""
    probabilities = softmax(scores)
    num_samples = scores.shape[0]

    correct_probabilities = probabilities[np.arange(num_samples), y]

    return float(-np.mean(np.log(np.maximum(correct_probabilities, 1e-12))))


def sanity_check_losses(num_classes: int = 10, num_samples: int = 100) -> None:
    """Small random scores: softmax ~ log(10) ~ 2.30, SVM ~ C-1 = 9"""
    scores = 0.001 * np.random.randn(num_samples, num_classes)
    y = np.random.randint(0, num_classes, size=num_samples)

    svm_loss = svm_hinge_loss(scores, y)
    ce_loss = cross_entropy_loss(scores, y)

    print(f"SVM Loss: {svm_loss:.4f}")
    print(f"Cross-Entropy Loss: {ce_loss:.4f}")

    assert np.isclose(svm_loss, num_classes - 1, atol=1.5), f"SVM {svm_loss}"
    assert np.isclose(ce_loss, np.log(num_classes), atol=0.3), f"CE {ce_loss}"
