import pandas as pd

df = pd.read_csv("data/raw/creditcard.csv")

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum().sum())

print("\n========== DUPLICATES ==========")
print(df.duplicated().sum())

print("\n========== CLASS DISTRIBUTION ==========")
print(df["Class"].value_counts())
print("\nClass percentages:")
print((df["Class"].value_counts(normalize=True) * 100).round(4))

print("\n========== STATISTICAL SUMMARY ==========")
print(df[["Time", "Amount"]].describe())

print("\n========== FRAUD VS LEGITIMATE ==========")
print(df.groupby("Class")["Amount"].agg(["count", "mean", "median", "max"]))
