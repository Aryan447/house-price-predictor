"""
Train a Linear Regression model for house price prediction.
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.datasets import fetch_california_housing
import os

def load_data():
    print("Loading dataset...")
    housing = fetch_california_housing()
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['PRICE'] = housing.target
    print(f"Dataset shape: {df.shape}")
    return df

def preprocess_data(df):
    print("\nPreprocessing data...")
    X = df.drop('PRICE', axis=1)
    y = df['PRICE']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Training set size: {X_train_scaled.shape[0]}")
    print(f"Test set size: {X_test_scaled.shape[0]}")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_model(X_train, y_train):
    print("\nTraining Linear Regression model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("Model training completed!")
    return model

def evaluate_model(model, X_test, y_test):
    print("\nEvaluating model...")
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print(f"\nModel Performance Metrics:")
    print(f"{'='*50}")
    print(f"R² Score: {r2:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"{'='*50}")

    return r2, rmse, mae

def save_model(model, scaler, filename='model.pkl'):
    print(f"\nSaving model to {filename}...")
    os.makedirs('models', exist_ok=True)

    model_data = {
        'model': model,
        'scaler': scaler
    }

    with open(filename, 'wb') as f:
        pickle.dump(model_data, f)

    print("Model saved successfully!")

def main():
    print("="*60)
    print("HOUSE PRICE PREDICTION MODEL TRAINING")
    print("="*60)

    df = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    model = train_model(X_train, y_train)
    r2, rmse, mae = evaluate_model(model, X_test, y_test)
    save_model(model, scaler)

    print("\n" + "="*60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)

if __name__ == "__main__":
    main()
