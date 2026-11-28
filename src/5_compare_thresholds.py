
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load test data
data = np.load("dataset/processed/train_test_data.npz")

X_test = data["X_test"]
y_test = data["y_test"]

# 2. Load trained model
model = joblib.load("models/xgboost_model.joblib")

# 3. Get prediction probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# 4. Define thresholds
best_threshold = joblib.load(
    "models/decision_threshold.joblib"
)

thresholds = [0.40, 0.50, best_threshold]

print("\n========== THRESHOLD COMPARISON ==========")

# 5. Test each threshold
for threshold in thresholds:

    y_pred = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("\nThreshold:", threshold)

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

print("\nComparison completed successfully!")
