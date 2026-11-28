
from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import math

app = Flask(
    __name__,
    template_folder="app/templates",
    static_folder="app/static"
)

# Load saved machine learning files
model = joblib.load("models/xgboost_model.joblib")
preprocessor = joblib.load("models/preprocessor.joblib")
threshold = joblib.load("models/decision_threshold.joblib")


# Numerical limits based on the training dataset
numeric_limits = {
    "Age": (18, 69),
    "Income": (15000, 149999),
    "LoanAmount": (5000, 249999),
    "CreditScore": (300, 849),
    "MonthsEmployed": (0, 119),
    "NumCreditLines": (1, 4),
    "InterestRate": (2, 25),
    "LoanTerm": (12, 60),
    "DTIRatio": (0.1, 0.9)
}

# Fields that must contain whole numbers
integer_fields = [
    "Age", "Income", "LoanAmount", "CreditScore",
    "MonthsEmployed", "NumCreditLines", "LoanTerm"
]

# Allowed dropdown values
allowed_values = {
    "Education": ["Bachelor's", "High School", "Master's", "PhD"],
    "EmploymentType": [
        "Full-time", "Part-time", "Self-employed", "Unemployed"
    ],
    "MaritalStatus": ["Divorced", "Married", "Single"],
    "HasMortgage": ["No", "Yes"],
    "HasDependents": ["No", "Yes"],
    "LoanPurpose": ["Auto", "Business", "Education", "Home", "Other"],
    "HasCoSigner": ["No", "Yes"]
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        details = request.get_json(silent=True)

        # Check whether valid JSON was received
        if not isinstance(details, dict):
            return jsonify({
                "error": "Invalid application data."
            }), 400

        # Check required fields
        required_fields = list(numeric_limits.keys()) + list(allowed_values.keys())

        for field in required_fields:
            if field not in details or details[field] is None or str(details[field]).strip() == "":
                return jsonify({
                    "error": f"{field} is required."
                }), 400

        # Validate numerical fields
        numeric_data = {}

        for field, limits in numeric_limits.items():

            try:
                value = float(details[field])
            except (ValueError, TypeError):
                return jsonify({
                    "error": f"{field} must be a valid number."
                }), 400

            if not math.isfinite(value):
                return jsonify({
                    "error": f"{field} must be a valid finite number."
                }), 400

            minimum, maximum = limits

            if value < minimum or value > maximum:
                return jsonify({
                    "error": f"{field} must be between {minimum} and {maximum}."
                }), 400

            if field in integer_fields and not value.is_integer():
                return jsonify({
                    "error": f"{field} must be a whole number."
                }), 400

            if field in integer_fields:
                numeric_data[field] = int(value)
            else:
                numeric_data[field] = value

        # Validate dropdown fields
        categorical_data = {}

        for field, options in allowed_values.items():

            value = details[field]

            if value not in options:
                return jsonify({
                    "error": f"Invalid selection for {field}."
                }), 400

            categorical_data[field] = value

        # Combine applicant information
        applicant_data = {**numeric_data, **categorical_data}

        input_data = pd.DataFrame([applicant_data])

        # Apply saved preprocessing
        processed_data = preprocessor.transform(input_data)

        # Predict default probability
        probability = model.predict_proba(processed_data)[0][1]

        # Apply saved decision threshold
        if probability >= threshold:
            prediction = "High Risk"
        else:
            prediction = "Low Risk"

        return jsonify({
            "prediction": prediction,
            "probability": round(float(probability) * 100, 2),
            "threshold": round(float(threshold) * 100, 2)
        })

    except Exception as e:
        print("Prediction Error:", e)

        return jsonify({
            "error": "Something went wrong while processing the prediction."
        }), 400


if __name__ == "__main__":
    app.run(debug=True)
