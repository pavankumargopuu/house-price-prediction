import joblib
import pandas as pd
import numpy as np
import os

MODEL_PATH = os.path.join('models', 'house_price_model.pkl')
COLS_PATH = os.path.join('models', 'model_columns.pkl')

def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(COLS_PATH):
        raise FileNotFoundError("Model files not found. Please train the model first.")
    model = joblib.load(MODEL_PATH)
    model_columns = joblib.load(COLS_PATH)
    return model, model_columns

def predict_single_price(model, model_columns, sq_ft, bedrooms, bathrooms, area_type):
    """
    Predicts price for a single input.
    """
    input_data = pd.DataFrame({
        'Square_Feet': [sq_ft],
        'Bedrooms': [bedrooms],
        'Bathrooms': [bathrooms],
        'Area_Type': [area_type]
    })
    
    # Preprocess
    input_processed = pd.get_dummies(input_data, columns=['Area_Type'])
    
    # Reindex to match model columns (fill missing with 0)
    input_processed = input_processed.reindex(columns=model_columns, fill_value=0)
    
    prediction = model.predict(input_processed)[0]
    return prediction
