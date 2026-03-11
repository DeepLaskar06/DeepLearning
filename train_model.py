import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout
import pickle

# 1. Load Data
try:
    df = pd.read_csv("cleaned_transactions.csv")
except FileNotFoundError:
    print("Please run data_pipeline.py first!")
    exit()

# 2. Prepare Features (X) and Target (y)
X = df.drop('isFraud', axis=1)
y = df['isFraud']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Scale Features (Crucial for Deep Learning)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save the scaler for the API to use later
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# 4. Build Neural Network Architecture
model = Sequential([
    Dense(32, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.2), # Prevents overfitting
    Dense(16, activation='relu'),
    Dropout(0.2),
    Dense(1, activation='sigmoid') # Sigmoid outputs a probability between 0 and 1
])

# Compile Model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# 5. Train Model
print("Training the Deep Learning Model...")
history = model.fit(
    X_train_scaled, y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_test_scaled, y_test),
    verbose=1
)

# 6. Save Model
model.save("fraud_detection_model.keras")
print("Model saved to 'fraud_detection_model.keras'.")