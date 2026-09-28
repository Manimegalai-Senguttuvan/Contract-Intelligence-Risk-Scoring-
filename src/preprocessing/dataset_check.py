import pandas as pd

file = "dataset/raw/cuad_clean.csv"

df = pd.read_csv(file)

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nNumber of clause types:")
print(df["clause_type"].nunique())

print("\nClause types:")
print(df["clause_type"].value_counts())