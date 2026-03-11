from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import tensorflow as tf
import pickle
import numpy as np
import pandas as pd

# Initialize App
app = FastAPI(title="Fraud Detection API", description="Predicts transaction fraud probability")

# Load Model and Scaler
try:
    model = tf.keras.models.load_model("fraud_detection_model.keras")
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except Exception as e:
    print(f"Error loading model/scaler: {e}. Run train_model.py first.")

# Define the expected JSON payload using Pydantic
class Transaction(BaseModel):
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float
    type_CASH_OUT: int = 0
    type_DEBIT: int = 0
    type_PAYMENT: int = 0
    type_TRANSFER: int = 0

@app.post("/predict")
def predict_fraud(transaction: Transaction):
    try:
        # Convert incoming JSON to dictionary, then to DataFrame
        data = transaction.model_dump()
        
        # Calculate engineered features exactly as done in training
        data['origBalanceDiff'] = data['oldbalanceOrg'] - data['newbalanceOrig']
        data['destBalanceDiff'] = data['newbalanceDest'] - data['oldbalanceDest']
        
        # Ensure column order matches training data
        feature_names = scaler.feature_names_in_
        df = pd.DataFrame([data], columns=feature_names)
        
        # Scale the data
        scaled_features = scaler.transform(df)
        
        # Predict probability
        prediction = model.predict(scaled_features)
        fraud_probability = float(prediction[0][0])
        
        # Classify based on a threshold (e.g., 50%)
        is_fraudulent = bool(fraud_probability > 0.50)
        
        return {
            "fraud_probability": round(fraud_probability, 4),
            "is_fraudulent": is_fraudulent,
            "status": "success"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Health check endpoint
@app.get("/")
def root():
    return {"message": "Fraud Detection API is running. Send POST requests to /predict."}