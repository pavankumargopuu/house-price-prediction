import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
import os

MODEL_PATH = os.path.join('models', 'house_price_model.pkl')

def train_model(df):
    """
    Trains a Linear Regression model on the processed dataframe.
    Saves the model to models/house_price_model.pkl.
    Returns model, X_test, y_test, and feature columns for evaluation.
    """
    print("Preparing data for training...")
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train
    print("Training Linear Regression Model...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("Training complete.")
    
    # Save Model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    # Also save the column names to ensure input consistency during prediction
    joblib.dump(X.columns.tolist(), os.path.join('models', 'model_columns.pkl'))
    
    print(f"Model saved to {MODEL_PATH}")
    
    return model, X_test, y_test
