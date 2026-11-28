
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Load dataset
data = pd.read_csv("dataset/Loan_default.csv")

# Remove LoanID
data = data.drop("LoanID", axis=1)

# Separate features and target
X = data.drop("Default", axis=1)
y = data["Default"]

# Identify numerical and categorical columns
numerical_columns = X.select_dtypes(include=["int64", "float64"]).columns
categorical_columns = X.select_dtypes(include=["object"]).columns

print("Numerical columns:", list(numerical_columns))
print("Categorical columns:", list(categorical_columns))

# Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numerical_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         categorical_columns)
    ]
)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Fit on training data and transform both sets
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("dataset/processed", exist_ok=True)

# Save preprocessing object
joblib.dump(preprocessor, "models/preprocessor.joblib")

# Save processed data
np.savez_compressed(
    "dataset/processed/train_test_data.npz",
    X_train=X_train_processed,
    X_test=X_test_processed,
    y_train=y_train.to_numpy(),
    y_test=y_test.to_numpy()
)

# Display results
print("\n========== PREPROCESSING RESULTS ==========")
print("Training records:", X_train_processed.shape[0])
print("Testing records:", X_test_processed.shape[0])
print("Features after encoding:", X_train_processed.shape[1])

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True) * 100)

print("\nPreprocessor saved successfully!")
print("Processed data saved successfully!")
