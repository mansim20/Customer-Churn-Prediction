import joblib

# Load model
model = joblib.load("../models/churn_model.pkl")

# Load feature columns
feature_columns = joblib.load("../models/feature_columns.pkl")

print("Model Loaded Successfully!")
print("\nNumber of Features:", len(feature_columns))

print("\nFirst 10 Features:")
print(feature_columns[:10])