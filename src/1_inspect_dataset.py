
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/Loan_default.csv")

# 1. Display first five rows
print("\n========== FIRST 5 RECORDS ==========")
print(data.head())

# 2. Display dataset shape
print("\n========== DATASET SHAPE ==========")
print("Rows:", data.shape[0])
print("Columns:", data.shape[1])

# 3. Display column names
print("\n========== COLUMN NAMES ==========")
print(data.columns.tolist())

# 4. Display data types
print("\n========== DATA TYPES ==========")
print(data.dtypes)

# 5. Check missing values
print("\n========== MISSING VALUES ==========")
print(data.isnull().sum())

# 6. Check duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print(data.duplicated().sum())

# 7. Check target column
print("\n========== DEFAULT DISTRIBUTION ==========")
print(data["Default"].value_counts())

# 8. Display target percentages
print("\n========== DEFAULT PERCENTAGES ==========")
print(data["Default"].value_counts(normalize=True) * 100)

print("\n========== INSPECTION COMPLETED ==========")
