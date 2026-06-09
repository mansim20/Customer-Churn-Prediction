import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("../dataset/Telco-Customer-Churn.csv")

# Data Cleaning
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.dropna(inplace=True)

# Remove customerID
df.drop("customerID", axis=1, inplace=True)

# Convert categorical columns to numeric
df = pd.get_dummies(df, drop_first=True)

# Features and Target
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

joblib.dump(X.columns.tolist(), "../models/feature_columns.pkl")

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save Model
joblib.dump(model, "../models/churn_model.pkl")

print("Model Saved Successfully!")

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nAccuracy Score:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))