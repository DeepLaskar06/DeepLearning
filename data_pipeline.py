import sqlite3
import pandas as pd
import numpy as np

def create_dummy_db(db_name="bank_transactions.db"):
    """Simulates a banking database with dummy transaction data."""
    conn = sqlite3.connect(db_name)
    cursor = conn.cursor()
    
    # Create table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS transactions (
            step INTEGER, type TEXT, amount REAL, 
            oldbalanceOrg REAL, newbalanceOrig REAL,
            oldbalanceDest REAL, newbalanceDest REAL,
            isFraud INTEGER
        )
    ''')
    
    # Insert dummy data (imbalanced to mimic real life)
    data = [
        (1, 'PAYMENT', 9839.64, 170136.0, 160296.36, 0.0, 0.0, 0),
        (1, 'TRANSFER', 181.0, 181.0, 0.0, 0.0, 0.0, 1), # Fraud
        (1, 'CASH_OUT', 181.0, 181.0, 0.0, 21182.0, 0.0, 1), # Fraud
        (2, 'PAYMENT', 11668.14, 41554.0, 29885.86, 0.0, 0.0, 0),
        (2, 'TRANSFER', 50000.0, 100000.0, 50000.0, 0.0, 50000.0, 0)
    ] * 200 # Multiply to get enough data for a basic model run
    
    cursor.executemany('''
        INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', data)
    conn.commit()
    return conn

def extract_and_clean_data(conn):
    """Extracts data using SQL and performs feature engineering."""
    print("Executing SQL query to extract data...")
    query = """
        SELECT 
            type, amount, oldbalanceOrg, newbalanceOrig, 
            oldbalanceDest, newbalanceDest, isFraud
        FROM transactions
    """
    df = pd.read_sql_query(query, conn)
    
    # Cleaning & Feature Engineering
    print("Cleaning data...")
    # One-hot encode the categorical 'type' column
    df = pd.get_dummies(df, columns=['type'], drop_first=True)
    
    # Feature: difference in balances
    df['origBalanceDiff'] = df['oldbalanceOrg'] - df['newbalanceOrig']
    df['destBalanceDiff'] = df['newbalanceDest'] - df['oldbalanceDest']
    
    # Ensure boolean columns are numeric (for TensorFlow)
    for col in df.columns:
        if df[col].dtype == bool:
            df[col] = df[col].astype(int)

    return df

if __name__ == "__main__":
    db_conn = create_dummy_db()
    cleaned_data = extract_and_clean_data(db_conn)
    cleaned_data.to_csv("cleaned_transactions.csv", index=False)
    print("Pipeline complete. Cleaned data saved to 'cleaned_transactions.csv'.")