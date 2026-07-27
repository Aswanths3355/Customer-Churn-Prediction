import joblib
import pandas as pd

# Load model and columns
model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")

# Sample customer
customer = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 24,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5,
    "TotalCharges": 2052.0
}

# Convert to DataFrame
customer_df = pd.DataFrame([customer])

# One-hot encode
customer_df = pd.get_dummies(customer_df)

# Match training columns
customer_df = customer_df.reindex(columns=model_columns, fill_value=0)

# Predict
prediction = model.predict(customer_df)

if prediction[0] == 1:
    print("❌ Customer is likely to Churn")
else:
    print("✅ Customer is likely to Stay")