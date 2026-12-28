"""Logistic regression from scratch (standard library only).

Deliberately dependency-free: standardisation, full-batch gradient
descent with L2 regularisation, and the usual classification metrics
including ROC-AUC via the rank (Mann-Whitney) statistic. Writing it by
hand keeps every step auditable, which matters when a churn score has
to be explained to a business stakeholder.
"""

from __future__ import annotations

import math
import random


def sigmoid(z: float) -> float:
    # Numerically stable in both tails.
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _validate_labels(y, scores=None):
    """Reject inputs that would otherwise be silently truncated/dropped.

    zip() stops at the shorter sequence and the split below only picks
    labels 0/1, so a length mismatch or a stray label (e.g. 2) used to
    vanish from the data instead of raising.
    """
    if not len(y):
        raise ValueError("y must not be empty")
    if any(v not in (0, 1) for v in y):
        raise ValueError("labels must be 0 or 1")
    if scores is not None:
        if len(scores) != len(y):
            raise ValueError("y and scores must have the same length")
        if any(not math.isfinite(s) or not 0.0 <= s <= 1.0 for s in scores):
            raise ValueError("scores must be finite probabilities in [0, 1]")


def stratified_split(X, y, test_ratio=0.25, seed=42):
    """Split keeping the churn rate (almost) equal in train and test."""
    if len(X) != len(y):
        raise ValueError("X and y must have the same length")
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1 (exclusive)")
    _validate_labels(y)
    rng = random.Random(seed)
    pos = [i for i, v in enumerate(y) if v == 1]
    neg = [i for i, v in enumerate(y) if v == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_pos = int(len(pos) * test_ratio)
    n_neg = int(len(neg) * test_ratio)
    test_idx = sorted(pos[:n_pos] + neg[:n_neg])
    train_idx = sorted(pos[n_pos:] + neg[n_neg:])
    pick = lambda idx, data: [data[i] for i in idx]  # noqa: E731
    return (pick(train_idx, X), pick(train_idx, y),
            pick(test_idx, X), pick(test_idx, y))


class StandardScaler:
    """Z-score scaling fitted on the training set only (no leakage)."""

    def fit(self, X):
        n, d = len(X), len(X[0])
        self.means_ = [sum(row[j] for row in X) / n for j in range(d)]
        self.stds_ = []
        for j in range(d):
            var = sum((row[j] - self.means_[j]) ** 2 for row in X) / n
            self.stds_.append(math.sqrt(var) or 1.0)  # constant column -> 1
        return self

    def transform(self, X):
        return [[(row[j] - self.means_[j]) / self.stds_[j]
                 for j in range(len(row))] for row in X]

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LogisticRegression:
    def __init__(self, learning_rate=0.1, epochs=800, l2=0.01):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.weights_: list[float] = []
        self.bias_ = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X, y):
        n, d = len(X), len(X[0])
        w = [0.0] * d
        b = 0.0
        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            loss = 0.0
            for row, label in zip(X, y):
                p = sigmoid(b + sum(wj * xj for wj, xj in zip(w, row)))
                err = p - label
                for j in range(d):
                    grad_w[j] += err * row[j]
                grad_b += err
                eps = 1e-12
                loss -= label * math.log(p + eps) + (1 - label) * math.log(1 - p + eps)
            for j in range(d):
                # L2 penalty is not applied to the bias term.
                w[j] -= self.learning_rate * (grad_w[j] / n + self.l2 * w[j])
            b -= self.learning_rate * grad_b / n
            self.loss_history_.append(loss / n)
        self.weights_, self.bias_ = w, b
        return self

    def predict_proba(self, X) -> list[float]:
        if not self.weights_:
            raise ValueError("model is not fitted yet; call fit() first")
        if any(len(row) != len(self.weights_) for row in X):
            raise ValueError(
                f"expected {len(self.weights_)} features per row")
        return [sigmoid(self.bias_ + sum(wj * xj for wj, xj in zip(self.weights_, row)))
                for row in X]

    def predict(self, X, threshold=0.5) -> list[int]:
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]


def confusion_matrix(y_true, y_pred) -> dict:
    _validate_labels(y_true)
    _validate_labels(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def roc_auc(y_true, scores) -> float:
    """AUC as P(score of a churner > score of a non-churner), ties = 0.5."""
    _validate_labels(y_true, scores)
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        raise ValueError("AUC needs both classes present")
    order = sorted(zip(scores, y_true))
    ranks: dict[int, float] = {}
    i = 0
    while i < len(order):  # average ranks for tied scores
        j = i
        while j + 1 < len(order) and order[j + 1][0] == order[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    rank_sum_pos = sum(ranks[k] for k, (_, y) in enumerate(order) if y == 1)
    return (rank_sum_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def evaluate(y_true, scores, threshold=0.5) -> dict:
    _validate_labels(y_true, scores)
    preds = [1 if s >= threshold else 0 for s in scores]
    cm = confusion_matrix(y_true, preds)
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    eps = 1e-12
    log_loss = -sum(y * math.log(s + eps) + (1 - y) * math.log(1 - s + eps)
                    for y, s in zip(y_true, scores)) / len(y_true)
    return {
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc(y_true, scores),
        "log_loss": log_loss,
        "confusion_matrix": cm,
        "threshold": threshold,
    }


def best_f1_threshold(y_true, scores) -> tuple[float, float]:
    """Scan thresholds; useful because 0.5 rarely suits imbalanced churn."""
    best_t, best_f1 = 0.5, -1.0
    for step in range(5, 96, 5):
        t = step / 100.0
        f1 = evaluate(y_true, scores, t)["f1"]
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t, best_f1
