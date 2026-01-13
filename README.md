# House Price Prediction Project

## Project Structure
```
House_Price_Prediction/
│
├── data/
│   ├── raw/                 # Original dataset
│   └── processed/           # Cleaned/Processed data
├── notebooks/               # Jupyter Notebooks for analysis
├── src/                     # Source code modules
├── models/                  # Serialized models
├── reports/                 # Generated figures and reports
├── app/                     # Web application code (optional)
├── main.py                  # Main entry point script
└── README.md
```

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the main pipeline:
```bash
python main.py
```
This will:
1. Generate/Load data.
2. Train the model.
3. Save the model to `models/`.
4. Generate evaluation plots in `reports/figures/`.
5. Launch an interactive prediction session in the terminal.
