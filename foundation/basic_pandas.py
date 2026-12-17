"""Exercise set 1 - Parts B & C: Pandas basics on the Titanic dataset."""
import pandas as pd
import seaborn as sns

df = sns.load_dataset("titanic")

# B1. Shape and column names
print("=== B1 ===")
rows, cols = df.shape
print("Rows:", rows, "| Columns:", cols)
print("Column names:", df.columns.tolist())

# B2. Missing values per column (only columns with missing values)
print("\n=== B2 ===")
missing = df.isna().sum()
print(missing[missing > 0])

# B3. Female passengers in first class
print("\n=== B3 ===")
female_first = df[(df["sex"] == "female") & (df["pclass"] == 1)]
print("Number of passengers:", len(female_first))

# B4. Age statistics by ticket class
print("\n=== B4 ===")
print(df.groupby("pclass")["age"].agg(["mean", "median", "count"]))

# B5. Survival rate by sex
print("\n=== B5 ===")
print(df.groupby("sex")["survived"].mean())

# B6. Family size and the 5 largest families
print("\n=== B6 ===")
df["family_size"] = df["sibsp"] + df["parch"] + 1
print(df.nlargest(5, "family_size")[["family_size", "survived"]])

# C1. Survival rate by age group
print("\n=== C1 ===")
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 18, 60, 150],
    right=False,
    labels=["Child", "Adult", "Senior"],
)
print(df.groupby("age_group", observed=True)["survived"].mean())

# C2. Survival rate by (sex, class) pair
print("\n=== C2 ===")
rate = df.groupby(["sex", "pclass"])["survived"].mean()
print(rate)
sex_hi, class_hi = rate.idxmax()
sex_lo, class_lo = rate.idxmin()
print(f"Highest: {sex_hi}, class {class_hi} -> {rate.max():.3f}")
print(f"Lowest:  {sex_lo}, class {class_lo} -> {rate.min():.3f}")

# C3. Passenger(s) who paid the highest fare - did they survive?
print("\n=== C3 ===")
print(df[df["fare"] == df["fare"].max()][["survived", "fare", "pclass", "sex", "age"]])
