"""Precision and recall on the digits dataset: by hand and with classification_report."""
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

digits = load_digits()
X, y = digits.data, digits.target

# cross_val_predict gives one out-of-fold prediction for every sample
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=78)
rf = RandomForestClassifier(random_state=78)
pred = cross_val_predict(rf, X, y, cv=skf)
cm = confusion_matrix(y, pred)

print("Total samples:", cm.sum(), "| Wrong predictions:", cm.sum() - cm.trace())
print("Accuracy:", round(cm.trace() / cm.sum(), 4))

# Precision and recall by hand for two classes
for positive in [1, 8]:
    tp = cm[positive, positive]
    precision = tp / cm[:, positive].sum()  # among predicted as `positive`
    recall = tp / cm[positive, :].sum()     # among truly `positive`
    print(f"Class {positive}: precision = {precision:.4f}, recall = {recall:.4f}")

print("\nClassification report:")
print(classification_report(y, pred))
