"""Exercise set 2: Pandas on a small self-made store dataset."""
import numpy as np
import pandas as pd

data = {
    "order_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    "customer": ["An", "Binh", "An", "Chi", "Dung", "Binh", "An", "Chi", "Em", "Dung", "Binh", "Em"],
    "product": ["Ao", "Quan", "Giay", "Ao", "Non", "Giay", "Quan", "Giay", "Ao", "Ao", "Non", "Quan"],
    "price": [200, 350, 800, 200, 100, 800, 350, 800, None, 200, 100, 350],
    "quantity": [2, 1, 1, 3, 2, 1, 2, 1, 1, 4, 3, 2],
    "city": ["HCM", "HN", "HCM", "DN", "HN", "HN", "HCM", "DN", "HCM", "HN", "HN", "DN"],
}
df = pd.DataFrame(data)

# A1. Shape and data types
print("=== A1 ===")
rows, cols = df.shape
print("Rows:", rows, "| Columns:", cols)
print(df.dtypes)

# A2. Missing values per column
print("\n=== A2 ===")
missing = df.isnull().sum()
print(missing[missing > 0])

# A3. Fill missing price with the median price of the same product
# transform("median") returns one value per row (aligned with df),
# so it can be passed directly to fillna.
df["price"] = df["price"].fillna(df.groupby("product")["price"].transform("median"))

# B1. Total per order
df["total"] = (df["price"] * df["quantity"]).astype(int)

# B2. Total revenue
print("\n=== B2 ===")
print("Total revenue:", df["total"].sum())

# B3. Revenue by city
print("\n=== B3 ===")
revenue_by_city = df.groupby("city")["total"].sum()
print(revenue_by_city)
print("Top city:", revenue_by_city.idxmax(), "with", revenue_by_city.max())

# B4. Revenue by product (descending) and share
print("\n=== B4 ===")
revenue_by_product = df.groupby("product")["total"].sum().sort_values(ascending=False)
share = revenue_by_product / revenue_by_product.sum() * 100
print(pd.DataFrame({"revenue": revenue_by_product, "share_%": share.round(1)}))

# C1. Customer who spent the most
print("\n=== C1 ===")
revenue_by_customer = df.groupby("customer")["total"].sum()
print("Top customer:", revenue_by_customer.idxmax(), "spent", revenue_by_customer.max())

# C2. Customers with 3 or more orders
print("\n=== C2 ===")
orders_per_customer = df.groupby("customer").size()
print(orders_per_customer[orders_per_customer >= 3])

# C3. Best-selling product (by quantity) in each city
print("\n=== C3 ===")
qty_by_city_product = df.groupby(["city", "product"])["quantity"].sum()
for city in qty_by_city_product.index.get_level_values(0).unique():
    part = qty_by_city_product.loc[city]  # Series: product -> quantity for this city
    print(city, "->", part.idxmax(), part.max())


# D1. Pure Python functions
def total_price(price, quantity):
    return round(price * quantity, 2)


def apply_discount(total):
    """10% off when total >= 1000."""
    if total >= 1000:
        return round(total * 0.9, 2)
    return total


print("\n=== D1 ===")
print("total_price(200, 3) =", total_price(200, 3))
for t in [999, 1000, 1001]:  # boundary values
    print(t, "->", apply_discount(t))

# L1. Customer and total of orders in HN (using loc)
print("\n=== L1 ===")
print(df.loc[df["city"] == "HN", ["customer", "total"]])

# L2. Full row of the order with the largest total
print("\n=== L2 ===")
print(df.loc[df["total"].idxmax()])
print("All orders sharing the max total:")
print(df.loc[df["total"] == df["total"].max()])

# L3. size_order column: "Lon" (large) if total >= 700, else "Nho" (small)
print("\n=== L3 ===")
df["size_order"] = "Nho"
df.loc[df["total"] >= 700, "size_order"] = "Lon"
# Equivalent one-liner: np.where(df["total"] >= 700, "Lon", "Nho")
assert (df["size_order"] == np.where(df["total"] >= 700, "Lon", "Nho")).all()
print(df["size_order"].value_counts())
