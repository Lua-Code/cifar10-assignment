import numpy as np


class KNNClassifier:
    def __init__(self, k: int = 1):
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Just store the data"""
        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train must have the same length")

        if len(X_train) == 0:
            raise ValueError("Training data cannot be empty")

        self.X_train = X_train.astype(np.float32, copy=False)
        self.y_train = y_train

    def compute_distances(self, X_test: np.ndarray) -> np.ndarray:
        """Return (num_test, num_train) L2 distances. No loops"""
        if self.X_train is None:
            raise RuntimeError("Classifier must be fitted before computing distances")

        X_test = X_test.astype(np.float32, copy=False)

        test_squared = np.sum(X_test**2, axis=1, keepdims=True)
        train_squared = np.sum(self.X_train**2, axis=1)

        dot_products = X_test @ self.X_train.T

        squared_distances = test_squared - 2 * dot_products + train_squared

        np.maximum(squared_distances, 0, out=squared_distances)

        return np.sqrt(squared_distances)

    def predict_labels(self, dists: np.ndarray, k: int | None = None) -> np.ndarray:
        """For each row: indices of k smallest, majority vote (tie -> smallest label)"""
        if self.y_train is None:
            raise RuntimeError("Classifier must be fitted before prediction")

        k = self.k if k is None else k

        if not 0 < k <= len(self.y_train):
            raise ValueError("k must be between 1 and the training size")

        if dists.ndim != 2 or dists.shape[1] != len(self.y_train):
            raise ValueError("Distance matrix has an invalid shape")

        predictions = np.empty(dists.shape[0], dtype=self.y_train.dtype)

        for i, row in enumerate(dists):
            nearest_indices = np.argpartition(row, k - 1)[:k]
            nearest_labels = self.y_train[nearest_indices]

            labels, count = np.unique(nearest_labels, return_counts=True)

            predictions[i] = labels[np.argmax(count)]

        return predictions

    def predict(self, X_test: np.ndarray, k: int | None = None) -> np.ndarray:
        """compute_distances + predict_labels."""
        distances = self.compute_distances(X_test)
        return self.predict_labels(distances, k)


def cross_validate_k(
    X: np.ndarray, y: np.ndarray, k_values: list, num_folds: int = 5
) -> dict:
    """Split into folds (np.array_split), train on the rest, validate on one fold
    Return {k: [fold accuracies]}"""
    if len(X) != len(y):
        raise ValueError("X and y must have the same length")

    if not 2 <= num_folds <= len(X):
        raise ValueError("Invalid number of folds")

    if not k_values:
        raise ValueError("k_values cannot be empty")

    folds = np.array_split(np.arange(len(X)), num_folds)

    cv_results = {k: [] for k in k_values}

    for fold_idx in range(num_folds):
        val_indices = folds[fold_idx]

        train_indices = np.concatenate(
            [fold for i, fold in enumerate(folds) if i != fold_idx]
        )

        X_train, y_train = X[train_indices], y[train_indices]
        X_val, y_val = X[val_indices], y[val_indices]

        classifier = KNNClassifier()
        classifier.fit(X_train, y_train)

        distances = classifier.compute_distances(X_val)

        for k in k_values:
            predictions = classifier.predict_labels(distances, k)

            accuracy = np.mean(predictions == y_val)
            cv_results[k].append(float(accuracy))

    return cv_results


def best_k(cv_results: dict) -> tuple:
    """Return (best_k, mean_accuracy) by highest mean accuracy"""
    if not cv_results:
        raise ValueError("cv_results cannot be empty")

    mean_accuracies = {k: np.mean(accuracies) for k, accuracies in cv_results.items()}

    selected_k = max(mean_accuracies, key=lambda k: (mean_accuracies[k], -k))

    return selected_k, float(mean_accuracies[selected_k])
