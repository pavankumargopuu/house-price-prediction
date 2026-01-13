import pandas as pd
import numpy as np
import os

# Define paths relative to the project root (assuming script runs from root)
RAW_DATA_PATH = os.path.join('data', 'raw', 'house_price.csv')
PROCESSED_DATA_PATH = os.path.join('data', 'processed', 'cleaned_house_price.csv')

def create_sample_dataset():
    """Generates a synthetic dataset and saves it to data/raw."""
    print(f"Creating sample dataset at {RAW_DATA_PATH}...")
    np.random.seed(42)
    n_samples = 500
    
    sq_ft = np.random.randint(800, 3500, n_samples)
    bedrooms = np.random.randint(1, 6, n_samples)
    bathrooms = np.random.randint(1, 4, n_samples)
    area_type_code = np.random.randint(0, 3, n_samples) 
    area_type_map = {0: 'Rural', 1: 'Suburban', 2: 'Urban'}
    area_types = [area_type_map[code] for code in area_type_code]

    price = (50000 + 
             (area_type_code * 40000) + 
             (sq_ft * 150) + 
             (bedrooms * 10000) + 
             (bathrooms * 5000) + 
             np.random.normal(0, 10000, n_samples))

    data = pd.DataFrame({
        'Square_Feet': sq_ft,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Area_Type': area_types,
        'Price': np.round(price, 2)
    })
    
    os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)
    data.to_csv(RAW_DATA_PATH, index=False)
    print("Dataset created successfully.")
    return data

def load_and_preprocess_data():
    """
    Loads data from raw, preprocesses it (One-Hot Encoding), 
    saves to processed, and returns the dataframe.
    """
    if not os.path.exists(RAW_DATA_PATH):
        create_sample_dataset()
        
    print(f"Loading data from {RAW_DATA_PATH}...")
    df = pd.read_csv(RAW_DATA_PATH)
    
    # Preprocessing
    print("Preprocessing data...")
    # Convert 'Area_Type' into numerical variables
    df_processed = pd.get_dummies(df, columns=['Area_Type'], drop_first=False) # Keep all for clarity or drop_first=True for efficiency
    # Let's stick to consistent columns. To avoid issues with missing categories in small datasets, 
    # we force columns if known, but for this synthetic set, get_dummies is fine.
    # Note: Standard usage involves drop_first=True to avoid collinearity.
    df_processed = pd.get_dummies(df, columns=['Area_Type'], drop_first=True)

    os.makedirs(os.path.dirname(PROCESSED_DATA_PATH), exist_ok=True)
    df_processed.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"Processed data saved to {PROCESSED_DATA_PATH}")
    
    return df_processed
