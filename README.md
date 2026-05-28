# Big Mart Sales Predictor

Streamlit app for predicting Big Mart item outlet sales with a trained XGBoost model.

## Run locally

```powershell
.\run_app.ps1
```

The app runs from `app.py` and expects these project files to stay in the repository:

- `xgb_model.pkl`
- `model_features.pkl`
- `Data/Training_Dataset.csv`

## Streamlit Community Cloud

Deploy from GitHub with:

- Main file path: `app.py`
- Python version: `runtime.txt`
- Dependencies: `requirements.txt`
