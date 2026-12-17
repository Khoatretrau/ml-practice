"""Handwritten digit recognition (8x8 digits dataset from scikit-learn).

Steps: inspect the data, look at some images, train two models,
compare them with cross-validation, and inspect the mistakes.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

SHOW_PLOTS = True  # set to False to skip the image windows

# 1. Load and inspect the data
digits = load_digits()
print("data shape:  ", digits.data.shape)    # (1797, 64): each image flattened to 64 features
print("images shape:", digits.images.shape)  # (1797, 8, 8): the same data as 2D images
labels, counts = np.unique(digits.target, return_counts=True)
print("Samples per class:", dict(zip(labels.tolist(), counts.tolist())))

# 2. Look at the first 10 images
if SHOW_PLOTS:
    fig, axes = plt.subplots(2, 5, figsize=(8, 4))
    for ax, img, label in zip(axes.flatten(), digits.images, digits.target):
        ax.imshow(img, cmap="gray_r")
        ax.set_title(label)
        ax.axis("off")
    plt.suptitle("First 10 digits")
    plt.show()

# 3. Split features and labels
X, y = digits.data, digits.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=78
)

# 4. Train and evaluate two models
models = {
    "RandomForest": RandomForestClassifier(random_state=78),
    "LogisticRegression": LogisticRegression(max_iter=1000),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name} test accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")

# 5. Cross-validation
# The dataset is ordered, so shuffling inside StratifiedKFold gives a fairer estimate.
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=78)
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=skf)
    print(f"{name} CV: {scores.mean():.4f} +/- {scores.std():.4f}")

# Stability check: does the score depend on how the folds are shuffled?
print("\nRandomForest CV with different shuffle seeds:")
for seed in [0, 1, 2, 78]:
    s = cross_val_score(models["RandomForest"], X, y,
                        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed))
    print(f"  seed {seed:>2}: {s.mean():.4f} +/- {s.std():.4f}")

# 6. Inspect the mistakes of the Random Forest model
y_pred = models["RandomForest"].predict(X_test)
print("\nConfusion matrix (rows = true, columns = predicted):")
print(confusion_matrix(y_test, y_pred))

wrong = np.where(y_pred != y_test)[0]
print("Number of wrong predictions:", len(wrong))
if SHOW_PLOTS and len(wrong) > 0:
    n = min(len(wrong), 10)
    fig, axes = plt.subplots(1, n, figsize=(1.5 * n, 2), squeeze=False)
    for ax, i in zip(axes[0], wrong[:n]):
        ax.imshow(X_test[i].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"T:{y_test[i]} P:{y_pred[i]}")
        ax.axis("off")
    plt.suptitle("Wrong predictions (T = true, P = predicted)")
    plt.show()
