# Python, Pandas & Machine Learning Practice

My practice exercises while learning data analysis and machine learning with Python.

## Setup

```bash
pip install numpy pandas seaborn matplotlib scikit-learn
```

Run scripts from inside their folder (e.g. `cd ml && python confusion_matrix.py`),
because some scripts import `my_utils.py`.

## `foundation/` – Python and Pandas basics

| File | Content |
|---|---|
| `basic_python.py` | Lists, loops, functions and dictionaries |
| `basic_pandas.py` | Titanic dataset: missing values, filtering, `groupby`, `pd.cut`, survival rates |
| `practice2.py` | Small store dataset: filling missing values per group, revenue analysis, `loc`, `idxmax` |

## `ml/` – Machine learning with scikit-learn

| File | Content |
|---|---|
| `revision_iris.py` | Iris classification, Decision Tree vs Logistic Regression (cross-validation) |
| `revision_house.py` | California housing regression, Linear Regression vs Random Forest, overfitting check |
| `titanic.py` | Data cleaning and comparing 3 classifiers with cross-validation |
| `mnist_small.py` | Handwritten digits: visualization, model comparison, stratified K-fold, error analysis |
| `precision_recall.py` | Precision / recall computed by hand and with `classification_report` |
| `my_utils.py` | **My own implementations** of K-fold, stratified K-fold, confusion matrix, accuracy, precision / recall / F1 (micro, macro, weighted) |
| `confusion_matrix.py` | Tests `my_utils.py` against scikit-learn, including edge cases |
| `GridSearchCV.py` | Hand-written grid search with cross-validation, compared with scikit-learn's `GridSearchCV` |
