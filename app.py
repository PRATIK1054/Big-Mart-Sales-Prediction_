from pathlib import Path
from contextlib import contextmanager
import os
import sys
import warnings

import joblib
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "xgb_model.pkl"
FEATURES_PATH = BASE_DIR / "model_features.pkl"
TRAINING_DATA_PATH = BASE_DIR / "Data" / "Training_Dataset.csv"

CATEGORICAL_COLUMNS = [
    "Item_Identifier",
    "Item_Fat_Content",
    "Item_Type",
    "Outlet_Identifier",
    "Outlet_Size",
    "Outlet_Location_Type",
    "Outlet_Type",
]

FAT_CONTENT_FIXES = {
    "low fat": "Low Fat",
    "LF": "Low Fat",
    "reg": "Regular",
}


st.set_page_config(page_title="Big Mart Sales Predictor", layout="centered")


@contextmanager
def suppress_native_stderr():
    try:
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, OSError):
        yield
        return

    saved_stderr_fd = os.dup(stderr_fd)
    try:
        with open(os.devnull, "w") as devnull:
            os.dup2(devnull.fileno(), stderr_fd)
            yield
    finally:
        os.dup2(saved_stderr_fd, stderr_fd)
        os.close(saved_stderr_fd)


@st.cache_resource
def load_model_artifacts():
    with suppress_native_stderr(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="pickle")
        model = joblib.load(MODEL_PATH)
    return model, joblib.load(FEATURES_PATH)


@st.cache_data
def load_training_data():
    data = pd.read_csv(TRAINING_DATA_PATH)
    data["Item_Fat_Content"] = data["Item_Fat_Content"].replace(FAT_CONTENT_FIXES)
    data["Item_Weight"] = data["Item_Weight"].fillna(data["Item_Weight"].mean())
    data["Outlet_Size"] = data["Outlet_Size"].fillna(data["Outlet_Size"].mode()[0])
    return data


@st.cache_resource
def build_encoders():
    data = load_training_data()
    encoders = {}
    for column in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()
        encoder.fit(data[column].astype(str))
        encoders[column] = encoder
    return encoders


def options_for(data, column):
    values = data[column].dropna().astype(str).unique().tolist()
    return sorted(values)


def default_index(options, value):
    return options.index(value) if value in options else 0


try:
    model, feature_names = load_model_artifacts()
    training_data = load_training_data()
    encoders = build_encoders()
except FileNotFoundError as exc:
    st.error(f"Required file not found: {exc.filename}")
    st.stop()
except Exception as exc:
    st.error(f"Could not load the project artifacts: {exc}")
    st.stop()


with st.sidebar:
    st.header("Model Details")
    st.markdown(
        """
        **Model:** XGBoost Regressor

        **Task:** Predict `Item_Outlet_Sales`

        **Inputs:** Product features and outlet details

        **Training features:** `Item_Identifier`, `Item_Weight`,
        `Item_Fat_Content`, `Item_Visibility`, `Item_Type`, `Item_MRP`,
        `Outlet_Identifier`, `Outlet_Establishment_Year`, `Outlet_Size`,
        `Outlet_Location_Type`, `Outlet_Type`
        """
    )


st.title("Big Mart Product Sales Predictor")
st.subheader("Enter Product Details")

item_identifier_options = options_for(training_data, "Item_Identifier")
item_type_options = options_for(training_data, "Item_Type")
outlet_identifier_options = options_for(training_data, "Outlet_Identifier")
outlet_size_options = options_for(training_data, "Outlet_Size")
outlet_location_options = options_for(training_data, "Outlet_Location_Type")
outlet_type_options = options_for(training_data, "Outlet_Type")
year_options = sorted(training_data["Outlet_Establishment_Year"].dropna().astype(int).unique().tolist())

with st.form("prediction_form"):
    item_identifier = st.selectbox(
        "Item Identifier",
        item_identifier_options,
        index=default_index(item_identifier_options, "FDA15"),
    )
    item_weight = st.number_input(
        "Item Weight",
        min_value=0.0,
        max_value=30.0,
        value=12.5,
        step=0.1,
    )
    item_fat_content = st.selectbox("Item Fat Content", ["Low Fat", "Regular"])
    item_visibility = st.slider("Item Visibility", 0.0, 0.3, 0.05, step=0.001)
    item_type = st.selectbox(
        "Item Type",
        item_type_options,
        index=default_index(item_type_options, "Dairy"),
    )
    item_mrp = st.slider("Item MRP (INR)", 0.0, 300.0, 120.0, step=0.1)
    outlet_identifier = st.selectbox(
        "Outlet Identifier",
        outlet_identifier_options,
        index=default_index(outlet_identifier_options, "OUT049"),
    )
    outlet_establishment_year = st.selectbox(
        "Outlet Establishment Year",
        year_options,
        index=default_index(year_options, 1999),
    )
    outlet_size = st.selectbox(
        "Outlet Size",
        outlet_size_options,
        index=default_index(outlet_size_options, "Medium"),
    )
    outlet_location_type = st.selectbox(
        "Outlet Location Type",
        outlet_location_options,
        index=default_index(outlet_location_options, "Tier 1"),
    )
    outlet_type = st.selectbox(
        "Outlet Type",
        outlet_type_options,
        index=default_index(outlet_type_options, "Supermarket Type1"),
    )
    submitted = st.form_submit_button("Predict Sales")

if submitted:
    input_df = pd.DataFrame(
        {
            "Item_Identifier": [item_identifier],
            "Item_Weight": [item_weight],
            "Item_Fat_Content": [item_fat_content],
            "Item_Visibility": [item_visibility],
            "Item_Type": [item_type],
            "Item_MRP": [item_mrp],
            "Outlet_Identifier": [outlet_identifier],
            "Outlet_Establishment_Year": [outlet_establishment_year],
            "Outlet_Size": [outlet_size],
            "Outlet_Location_Type": [outlet_location_type],
            "Outlet_Type": [outlet_type],
        }
    )

    for column, encoder in encoders.items():
        input_df[column] = encoder.transform(input_df[column].astype(str))

    for column in feature_names:
        if column not in input_df.columns:
            input_df[column] = 0

    prediction = model.predict(input_df[feature_names])[0]
    st.success(f"Predicted Sales: INR {prediction:,.2f}")
