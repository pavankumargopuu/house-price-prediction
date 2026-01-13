from src.data_preprocessing import load_and_preprocess_data
from src.model_training import train_model
from src.model_evaluation import evaluate_model
from src.prediction import load_model, predict_single_price
import sys

def run_pipeline():
    print("--- Starting House Price Prediction Pipeline ---")
    
    # 1. Data
    df = load_and_preprocess_data()
    print("-" * 30)

    # 2. Training
    model, X_test, y_test = train_model(df)
    print("-" * 30)

    # 3. Evaluation
    evaluate_model(model, X_test, y_test)
    print("-" * 30)
    
    print("Pipeline completed successfully.")

def interactive_mode():
    print("\n--- Interactive Prediction Mode ---")
    try:
        model, model_cols = load_model()
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    while True:
        try:
            print("\nEnter details:")
            sq_ft = float(input("Square Feet: "))
            bedrooms = int(input("Bedrooms: "))
            bathrooms = int(input("Bathrooms: "))
            area_type = input("Area Type (Rural/Suburban/Urban): ").strip().capitalize()
            
            if area_type not in ['Rural', 'Suburban', 'Urban']:
                print("Unknown area type. Defaulting to Suburban.")
                area_type = 'Suburban'

            price = predict_single_price(model, model_cols, sq_ft, bedrooms, bathrooms, area_type)
            print(f"Estimated Price: ${price:,.2f}")
            
            cont = input("Predict another? (y/n): ").lower()
            if cont != 'y':
                break
        except ValueError:
            print("Invalid input. Please enter numbers.")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
            break

if __name__ == "__main__":
    # If arguments provided, run pipeline. If no args, run pipeline then interactive.
    # Actually, simpler: always run pipeline? Or ask user?
    # Let's run pipeline first to ensure model is fresh, then interactive.
    
    run_pipeline()
    interactive_mode()
