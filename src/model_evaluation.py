from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os

FIGURE_PATH = os.path.join('reports', 'figures', 'actual_vs_predicted.png')

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model and saves a comparison plot.
    """
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Model Performance:")
    print(f"Mean Squared Error: {mse:,.2f}")
    print(f"R-squared Score: {r2:.4f}")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, color='b')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Actual vs Predicted House Prices")
    plt.grid(True)
    
    os.makedirs(os.path.dirname(FIGURE_PATH), exist_ok=True)
    plt.savefig(FIGURE_PATH)
    print(f"Evaluation plot saved to {FIGURE_PATH}")
    # try:
    #     plt.show() # Optional: Show if environment supports it
    # except:
    #     pass
