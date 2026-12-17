"""Check the hand-written metrics in my_utils.py against scikit-learn.

Every line printed should be True.
"""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from my_utils import (accuracy_np, average_scores, confusion_matrix_np,
                      confusion_matrix_with_loop, per_class_metrics)

# ---------- Train a model on the digits dataset ----------
digits = load_digits()
X, y = digits.data, digits.target

# stratify=y keeps the label proportions the same in train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

rfc = RandomForestClassifier(random_state=0, n_jobs=-1, n_estimators=50,
                             max_depth=10, max_features="sqrt")
rfc.fit(X_train, y_train)
y_pred = rfc.predict(X_test)

# ---------- Compare with scikit-learn ----------
my_cm = confusion_matrix_with_loop(y_test, y_pred)
print("Confusion matrix:", np.array_equal(my_cm, confusion_matrix(y_test, y_pred)))

print("Accuracy:        ", np.isclose(accuracy_np(my_cm), accuracy_score(y_test, y_pred)))

sk = precision_recall_fscore_support(y_test, y_pred, average=None)
p, r, f = per_class_metrics(my_cm)
print("Per-class P/R/F1:", np.allclose(p, sk[0]), np.allclose(r, sk[1]), np.allclose(f, sk[2]))

for avg in ["micro", "macro", "weighted"]:
    sk = precision_recall_fscore_support(y_test, y_pred, average=avg)
    mine = average_scores(my_cm, average=avg)
    print(f"{avg:<9} P/R/F1:", np.allclose(mine, sk[:3]))

# ---------- Edge cases ----------
print("\nEdge cases (macro average):")
testcases = [
    ("class 2 never predicted", np.array([0, 1, 2, 2]), np.array([0, 0, 1, 1])),
    ("class 2 not in y_true  ", np.array([0, 0, 1, 1]), np.array([0, 2, 1, 1])),
    ("non-contiguous labels  ", np.array([3, 5, 5, 9]), np.array([3, 5, 9, 9])),
]

for name, y_true, y_pred in testcases:
    sk = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    my_cm, labels = confusion_matrix_np(y_true, y_pred)
    mine = average_scores(my_cm, average="macro")
    print(f"  {name}: {np.allclose(mine, sk[:3])}"
          f"  mine={np.round(mine, 4)}  sklearn={np.round(sk[:3], 4)}")
