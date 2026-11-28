
import numpy as np
import joblib
import os

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve
)

# 1. Load processed data
data = np.load("dataset/processed/train_test_data.npz")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

# 2. Split training data for validation
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

# 3. Calculate class imbalance
negative = np.sum(y_subtrain == 0)
positive = np.sum(y_subtrain == 1)

class_weight = negative / positive

print("Class weight:", round(class_weight, 2))

# 4. Create XGBoost model
model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=class_weight,
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)

# 5. Train model
print("\nTraining XGBoost model...")

model.fit(X_subtrain, y_subtrain)

# 6. Find best threshold using validation data
val_probability = model.predict_proba(X_val)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_probability
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_scores)
best_threshold = thresholds[best_index]

print("\nBest threshold:", round(best_threshold, 4))
print("Validation F1-score:", round(f1_scores[best_index], 4))

# 7. Retrain model using full training data
print("\nRetraining model on full training data...")

model.fit(X_train, y_train)

# 8. Predict on test data
y_probability = model.predict_proba(X_test)[:, 1]

# Default threshold
y_pred_default = (y_probability >= 0.5).astype(int)

# Optimized threshold
y_pred = (y_probability >= best_threshold).astype(int)

# 9. Evaluate model
print("\n========== DEFAULT THRESHOLD (0.5) ==========")

print("Accuracy:", round(
    accuracy_score(y_test, y_pred_default) * 100, 2
), "%")

print("\n========== OPTIMIZED THRESHOLD ==========")

print("Accuracy:", round(
    accuracy_score(y_test, y_pred) * 100, 2
), "%")

print("ROC-AUC:", round(
    roc_auc_score(y_test, y_probability), 4
))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 10. Save model and threshold
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/xgboost_model.joblib")

joblib.dump(
    float(best_threshold),
    "models/decision_threshold.joblib"
)

print("\nModel saved successfully!")
print("Threshold saved successfully!")
