import json
import math
from dataclasses import dataclass
from typing import List


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass
class LinearRegressionGD:
    learning_rate: float = 0.01
    num_epochs: int = 1000
    weights: List[float] | None = None

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        if not X:
            self.weights = []
            return
        num_features = len(X[0])
        self.weights = [0.0] * num_features
        for _ in range(self.num_epochs):
            gradients = [0.0] * num_features
            n = float(len(X))
            for xi, yi in zip(X, y):
                pred = dot(self.weights, xi)
                err = pred - yi
                for j in range(num_features):
                    gradients[j] += (2.0 / n) * err * xi[j]
            for j in range(num_features):
                self.weights[j] -= self.learning_rate * gradients[j]

    def predict(self, X: List[List[float]]) -> List[float]:
        if self.weights is None:
            return [0.0 for _ in X]
        return [dot(self.weights, xi) for xi in X]

    def save(self, path: str) -> None:
        payload = {
            "type": "linear_regression_gd",
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "weights": self.weights,
        }
        with open(path, "w") as f:
            json.dump(payload, f)

    @staticmethod
    def load(path: str) -> "LinearRegressionGD":
        with open(path, "r") as f:
            payload = json.load(f)
        model = LinearRegressionGD(
            learning_rate=payload.get("learning_rate", 0.01),
            num_epochs=payload.get("num_epochs", 1000),
        )
        model.weights = payload.get("weights")
        return model


@dataclass
class LogisticRegressionGD:
    learning_rate: float = 0.1
    num_epochs: int = 1000
    weights: List[float] | None = None

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        if not X:
            self.weights = []
            return
        num_features = len(X[0])
        self.weights = [0.0] * num_features
        for _ in range(self.num_epochs):
            gradients = [0.0] * num_features
            n = float(len(X))
            for xi, yi in zip(X, y):
                z = dot(self.weights, xi)
                p = sigmoid(z)
                err = p - yi
                for j in range(num_features):
                    gradients[j] += (1.0 / n) * err * xi[j]
            for j in range(num_features):
                self.weights[j] -= self.learning_rate * gradients[j]

    def predict_proba(self, X: List[List[float]]) -> List[float]:
        if self.weights is None:
            return [0.5 for _ in X]
        return [sigmoid(dot(self.weights, xi)) for xi in X]

    def predict(self, X: List[List[float]], threshold: float = 0.5) -> List[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

    def save(self, path: str) -> None:
        payload = {
            "type": "logistic_regression_gd",
            "learning_rate": self.learning_rate,
            "num_epochs": self.num_epochs,
            "weights": self.weights,
        }
        with open(path, "w") as f:
            json.dump(payload, f)

    @staticmethod
    def load(path: str) -> "LogisticRegressionGD":
        with open(path, "r") as f:
            payload = json.load(f)
        model = LogisticRegressionGD(
            learning_rate=payload.get("learning_rate", 0.1),
            num_epochs=payload.get("num_epochs", 1000),
        )
        model.weights = payload.get("weights")
        return model


def mean_squared_error(y_true: List[float], y_pred: List[float]) -> float:
    if not y_true:
        return 0.0
    s = 0.0
    for a, b in zip(y_true, y_pred):
        d = a - b
        s += d * d
    return s / float(len(y_true))


def accuracy_score(y_true: List[float], y_pred_labels: List[int]) -> float:
    if not y_true:
        return 0.0
    correct = 0
    for t, p in zip(y_true, y_pred_labels):
        if int(round(t)) == int(p):
            correct += 1
    return correct / float(len(y_true))

