"""Titanic survival prediction: clean the data and compare 3 models with cross-validation."""
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

df = sns.load_dataset("titanic")
print("Missing values before cleaning:")
print(df[["age", "fare", "sex", "pclass"]].isnull().sum())

# Keep a few useful columns
df = df[["survived", "pclass", "sex", "age", "fare", "sibsp", "parch"]].copy()

# Fill missing ages with the median age
df["age"] = df["age"].fillna(df["age"].median())
# Models need numbers: encode sex as 0/1
df["sex"] = df["sex"].map({"male": 0, "female": 1})

X = df[["pclass", "sex", "age", "fare", "sibsp", "parch"]]
y = df["survived"]

models = {
    "RandomForest": RandomForestClassifier(random_state=57),
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "DecisionTree": DecisionTreeClassifier(random_state=57),
}

# cross_val_score calls fit() on each fold by itself
print("\n5-fold cross-validation accuracy:")
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)
    print(f"{name:<20} {scores.round(3)} -> mean {scores.mean():.3f} +/- {scores.std():.3f}")
