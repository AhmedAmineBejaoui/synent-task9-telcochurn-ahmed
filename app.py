import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "churn_model.joblib"
METADATA_PATH = BASE_DIR / "model" / "model_metadata.json"
REQUIRED_METADATA_KEYS = {"feature_columns", "numeric_features", "categories"}


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH.name}. "
            "Restore it from the repository or retrain the model."
        )

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH.name}. "
            "Restore it from the repository or retrain the model."
        )

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not isinstance(metadata, dict):
        raise ValueError("Model metadata must be a JSON object.")

    missing_keys = REQUIRED_METADATA_KEYS - metadata.keys()
    if missing_keys:
        missing = ", ".join(sorted(missing_keys))
        raise ValueError(f"Model metadata is missing required keys: {missing}.")

    feature_columns = metadata["feature_columns"]
    numeric_features = metadata["numeric_features"]
    categories = metadata["categories"]
    if not isinstance(feature_columns, list) or not isinstance(numeric_features, list):
        raise ValueError("Model metadata feature lists are invalid.")
    if not isinstance(categories, dict):
        raise ValueError("Model metadata categories are invalid.")

    categorical_features = set(feature_columns) - set(numeric_features)
    if not categorical_features.issubset(categories):
        missing = ", ".join(sorted(categorical_features - categories.keys()))
        raise ValueError(f"Model metadata has no categories for: {missing}.")

    return metadata


st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📊",
    layout="centered",
)

st.title("📊 Telco Customer Churn Prediction")

st.write(
    "Enter customer information to estimate the probability "
    "that the customer will churn."
)

try:
    model = load_model()
    metadata = load_metadata()
except (FileNotFoundError, OSError, TypeError, ValueError) as error:
    st.error(f"Unable to load the prediction artifacts. {error}")
    st.stop()

st.markdown("---")

input_data = {}

for column in metadata["feature_columns"]:

    if column in metadata["numeric_features"]:

        if column == "SeniorCitizen":
            input_data[column] = st.selectbox(
                "Senior Citizen",
                [0, 1],
            )

        elif column == "tenure":
            input_data[column] = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=100,
                value=12,
                step=1,
            )

        elif column == "MonthlyCharges":
            input_data[column] = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=50.0,
                step=1.0,
            )

        elif column == "TotalCharges":
            input_data[column] = st.number_input(
                "Total Charges",
                min_value=0.0,
                value=500.0,
                step=10.0,
            )

        else:
            input_data[column] = st.number_input(
                column,
                value=0.0,
            )

    else:
        options = metadata["categories"].get(column, [])

        input_data[column] = st.selectbox(
            column.replace("_", " "),
            options,
        )


st.markdown("---")


if st.button(
    "🔮 Predict Churn",
    use_container_width=True,
):

    input_df = pd.DataFrame([input_data])

    prediction = model.predict(input_df)[0]
    churn_probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(
            f"⚠️ High churn risk — churn probability: "
            f"{churn_probability:.2%}",
        )
        st.write(
            "The model predicts that this customer is likely to churn."
        )
    else:
        st.success(
            f"✅ Low churn risk — churn probability: "
            f"{churn_probability:.2%}",
        )
        st.write(
            "The model predicts that this customer is likely to stay."
        )

    st.progress(float(churn_probability))

    st.caption(
        "This prediction is an estimate produced by the machine learning model "
        "and is not a guarantee of future customer behavior."
    )
