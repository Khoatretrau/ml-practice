"""A hand-written grid search with cross-validation, compared with
scikit-learn's GridSearchCV on the digits dataset.

Both use the same folds, so the mean scores should match.
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split

from my_utils import accuracy, make_stratified_folds

pd.set_option("display.width", 200)

digits = load_digits()
X, y = digits.data, digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Stratified folds keep the class ratio of every fold equal to the full training set
folds = make_stratified_folds(y_train, 5, 42)

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 10, 20],
    "max_features": ["sqrt", "log2"]
}  # 3 x 3 x 2 = 18 combinations

# ---------- My grid search ----------
results = []
for n_est, depth, mf in itertools.product(*param_grid.values()):
    scores = []
    for train_idx, val_idx in folds:
        clf = RandomForestClassifier(random_state=0, n_jobs=-1, n_estimators=n_est,
                                     max_depth=depth, max_features=mf)
        clf.fit(X_train[train_idx], y_train[train_idx])
        scores.append(accuracy(y_train[val_idx], clf.predict(X_train[val_idx])))
    results.append({
        "n_estimators": n_est,
        "max_depth": str(depth),
        "max_features": mf,
        "mean_acc": np.mean(scores),
        "std_acc": np.std(scores),
    })

mine = pd.DataFrame(results).sort_values("mean_acc", ascending=False)
print("--- My grid search ---")
print(mine.to_string(index=False))

# ---------- scikit-learn GridSearchCV ----------
grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=0),
    param_grid=param_grid,
    scoring="accuracy",
    cv=folds,
    n_jobs=-1,
)
grid.fit(X_train, y_train)

sk = pd.DataFrame(grid.cv_results_)
sk["max_depth"] = [str(p["max_depth"]) for p in grid.cv_results_["params"]]
sk = sk.rename(columns={"param_n_estimators": "n_estimators",
                        "param_max_features": "max_features"})
print("\n--- scikit-learn GridSearchCV ---")
print(sk[["n_estimators", "max_depth", "max_features", "mean_test_score", "std_test_score"]]
      .sort_values("mean_test_score", ascending=False).to_string(index=False))

# ---------- Evaluate the best model on the test set ----------
print("\nBest params:", grid.best_params_)
print("Test accuracy:", round(accuracy(y_test, grid.predict(X_test)), 4))
