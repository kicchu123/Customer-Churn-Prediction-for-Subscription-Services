"""
Customer Churn Prediction for Subscription Services
=================================================

This is a COMPLETE, end-to-end Machine Learning project suitable for GitHub.
It includes:
- Data loading
- Data preprocessing
- Exploratory analysis (basic)
- Model training
- Evaluation
- Model saving
- Prediction on new data

Dataset used: Telco Customer Churn (synthetic-compatible)
You can replace the CSV with your own subscription dataset.

Author: Kishore
Language: Python 3
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

def load_data():
    try:
        df = pd.read_csv("customer_churn.csv")
        print("Dataset loaded successfully")
    except:
        print("Dataset not found. Creating sample dataset...")
        df = create_sample_data()
        df.to_csv("customer_churn.csv", index=False)
        print("Sample dataset created as customer_churn.csv")
    return df


def create_sample_data():
    np.random.seed(42)
    data = {
        "gender": np.random.choice(["Male", "Female"], 500),
        "SeniorCitizen": np.random.choice([0, 1], 500),
        "Partner": np.random.choice(["Yes", "No"], 500),
        "Dependents": np.random.choice(["Yes", "No"], 500),
        "tenure": np.random.randint(1, 72, 500),
        "MonthlyCharges": np.random.uniform(20, 120, 500),
        "TotalCharges": np.random.uniform(100, 8000, 500),
        "Churn": np.random.choice(["Yes", "No"], 500)
    }
    return pd.DataFrame(data)


# --------------------------------------------------
# 2. DATA PREPROCESSING
# --------------------------------------------------

def preprocess_data(df):
    df = df.copy()

    label_encoders = {}

    for col in df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, label_encoders


# --------------------------------------------------
# 3. TRAIN MODEL
# --------------------------------------------------

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    return model


# --------------------------------------------------
# 4. SAVE MODEL
# --------------------------------------------------

def save_model(model, scaler):
    joblib.dump(model, "churn_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("Model and scaler saved")


# --------------------------------------------------
# 5. LOAD MODEL AND PREDICT
# --------------------------------------------------

def predict_new_customer(data):
    model = joblib.load("churn_model.pkl")
    scaler = joblib.load("scaler.pkl")

    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)

    return "Churn" if prediction[0] == 1 else "Not Churn"


# --------------------------------------------------
# 6. MAIN FUNCTION
# --------------------------------------------------

def main():
    df = load_data()

    print("\nDataset Preview:\n", df.head())

    X, y, scaler, encoders = preprocess_data(df)
    model = train_model(X, y)
    save_model(model, scaler)

    # Example Prediction
    sample_customer = np.array([[
        1, 0, 1, 0, 12, 75.5, 900
    ]])

    result = predict_new_customer(sample_customer)
    print("\nSample Customer Prediction:", result)


# --------------------------------------------------
# RUN PROJECT
# --------------------------------------------------

if __name__ == "__main__":
    main()
