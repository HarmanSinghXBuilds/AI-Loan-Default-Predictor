
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/Loan_default.csv")

# Remove LoanID because it is only an identifier
data = data.drop("LoanID", axis=1)

# Display numerical statistics
print("\n========== NUMERICAL DATA ==========")
print(data.describe())

# Display unique values in categorical columns
categorical_columns = data.select_dtypes(include="object").columns

print("\n========== CATEGORICAL DATA ==========")

for column in categorical_columns:
    print("\nColumn:", column)
    print(data[column].unique())

# Display target distribution
print("\n========== TARGET DISTRIBUTION ==========")
print(data["Default"].value_counts())

print("\nDATA EXPLORATION COMPLETED!")
