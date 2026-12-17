"""Exercise set 1 - Part A: Python basics (lists, loops, functions, dicts)."""

ages = [22, 38, 26, 35, 54, 2, 27, 14]

# A1. Min, max and mean of the list (without libraries)
print("=== A1 ===")
print("Min: ", min(ages))
print("Max: ", max(ages))
print("Mean:", sum(ages) / len(ages))

# A2. Print ages under 18 using for + if
print("\n=== A2 ===")
for age in ages:
    if age < 18:
        print("Age:", age)


# A3. Classify an age into a group
def age_classification(age):
    if age is None:
        return "Unknown"
    if age < 18:
        return "Child"
    if age <= 59:
        return "Adult"
    return "Senior"


print("\n=== A3 ===")
for a in [10, 35, 72]:
    print(a, "->", age_classification(a))

# A4. Count values with a dictionary (no libraries)
print("\n=== A4 ===")
sex = ["male", "female", "male", "male", "female"]
counts = {}
for s in sex:
    if s in counts:
        counts[s] += 1
    else:
        counts[s] = 1
print(counts)
