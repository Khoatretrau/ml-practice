"""Iris classification: Decision Tree vs Logistic Regression with 5-fold cross-validation."""
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

iris = load_iris()
X, y = iris.data, iris.target

models = {
    "DecisionTree": DecisionTreeClassifier(random_state=49),
    "LogisticRegression": LogisticRegression(max_iter=1000),
}
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)
    print(f"{name:<20} mean {scores.mean():.3f} | std {scores.std():.3f}")
