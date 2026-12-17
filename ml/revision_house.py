"""California housing (regression): Linear Regression vs Random Forest.

Comparing R2 on train and test shows whether a model overfits.
"""
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

housing = fetch_california_housing(as_frame=True)
X, y = housing.data, housing.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=49
)

models = {
    "LinearRegression": LinearRegression(),
    "RandomForest": RandomForestRegressor(random_state=49, n_jobs=-1),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"{name}:")
    print(f"  MAE test : {mean_absolute_error(y_test, y_pred):.4f}")
    print(f"  R2 train : {r2_score(y_train, model.predict(X_train)):.4f}")
    print(f"  R2 test  : {r2_score(y_test, y_pred):.4f}")
