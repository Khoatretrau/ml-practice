"""Hand-written versions of common scikit-learn utilities.

Each function is checked against scikit-learn in confusion_matrix.py.
"""
import numpy as np


# ---------- Cross-validation splits ----------

def make_folds(n, k, seed):
    """Return k (train_idx, val_idx) pairs over n samples.

    Equivalent idea to KFold(n_splits=k, shuffle=True, random_state=seed).
    """
    rng = np.random.default_rng(seed)
    shuffled_indices = rng.permutation(n)
    val_folds = np.array_split(shuffled_indices, k)

    folds = []
    for i in range(k):
        val_idx = val_folds[i]
        # Training indices = all folds except fold i
        train_idx = np.concatenate([val_folds[j] for j in range(k) if j != i])
        folds.append((train_idx, val_idx))
    return folds


def make_stratified_folds(y, k, seed):
    """Like make_folds, but each fold keeps the class proportions of y."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    val_folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        for i, part in enumerate(np.array_split(idx, k)):
            val_folds[i].append(part)
    val_folds = [np.concatenate(f) for f in val_folds]

    folds = []
    for i in range(k):
        train_idx = np.concatenate([val_folds[j] for j in range(k) if j != i])
        folds.append((train_idx, val_folds[i]))
    return folds


# ---------- Confusion matrix ----------

def confusion_matrix_with_loop(y_true, y_pred, n_classes=None):
    """Simple loop version.

    Limitation: labels must be non-negative integers 0..n-1, because they are
    used directly as row/column indices. See confusion_matrix_np for the
    general version.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if n_classes is None:
        n_classes = max(y_true.max(), y_pred.max()) + 1
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def confusion_matrix_np(y_true, y_pred):
    """Vectorized version that works with any (sortable) labels, e.g. 3, 5, 9.

    Returns (cm, labels), where labels[i] is the class of row/column i.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.unique(np.concatenate([y_true, y_pred]))  # sorted, unique
    t_idx = np.searchsorted(labels, y_true)  # label -> index
    p_idx = np.searchsorted(labels, y_pred)
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (t_idx, p_idx), 1)
    return cm, labels


# ---------- Accuracy ----------

def accuracy(y_true, y_pred):
    assert len(y_true) == len(y_pred)
    return np.mean(np.asarray(y_true) == np.asarray(y_pred))


def accuracy_np(cm):
    """Accuracy from a confusion matrix: correct predictions are on the diagonal."""
    return np.trace(cm) / np.sum(cm)


def accuracy_from_label(y_true, y_pred):
    """Accuracy with a plain Python loop."""
    match = 0
    for t, p in zip(y_true, y_pred):
        if t == p:
            match += 1
    return match / len(y_pred)


# ---------- Precision / Recall / F1 ----------

def per_class_metrics(cm):
    """Per-class precision, recall and F1. Division by zero gives 0.0."""
    tp = np.diag(cm)
    true_sum = cm.sum(axis=1)     # tp + fn (support)
    predict_sum = cm.sum(axis=0)  # tp + fp

    precision = np.divide(tp, predict_sum, out=np.zeros_like(tp, dtype=float),
                          where=predict_sum != 0)
    recall = np.divide(tp, true_sum, out=np.zeros_like(tp, dtype=float),
                       where=true_sum != 0)
    denom_f1 = precision + recall
    f1 = np.divide(2 * precision * recall, denom_f1,
                   out=np.zeros_like(tp, dtype=float), where=denom_f1 != 0)
    return precision, recall, f1


def average_scores(cm, average="macro"):
    """Averaged precision, recall, F1: 'micro', 'macro' or 'weighted'."""
    tp = np.diag(cm)
    true_sum = cm.sum(axis=1)
    predict_sum = cm.sum(axis=0)

    if average == "micro":
        # Pool TP / FP / FN over all classes, then compute once
        total_tp = tp.sum()
        total_fp = (predict_sum - tp).sum()
        total_fn = (true_sum - tp).sum()
        precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
        recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return float(precision), float(recall), float(f1)

    precision, recall, f1 = per_class_metrics(cm)

    if average == "macro":
        # Unweighted mean over classes
        return float(precision.mean()), float(recall.mean()), float(f1.mean())

    if average == "weighted":
        # Mean weighted by support (number of true samples per class)
        support_sum = true_sum.sum()
        if support_sum == 0:
            return 0.0, 0.0, 0.0
        w = true_sum / support_sum
        return float(precision @ w), float(recall @ w), float(f1 @ w)

    raise ValueError("average must be 'micro', 'macro' or 'weighted'")
