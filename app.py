"""
Streamlit app: Bengaluru House Price Predictor
================================================
Loads the trained pipeline (model.pkl) and metadata (model_metadata.json)
produced by train_model.py, and serves an interactive prediction UI.
"""

import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Bengaluru House Price Predictor",
    page_icon="🏠",
    layout="centered",
)


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


@st.cache_data
def load_metadata():
    with open("model_metadata.json") as f:
        return json.load(f)


model = load_model()
meta = load_metadata()

st.title("🏠 Bengaluru House Price Predictor")
st.write(
    "Estimate the price (in lakh INR) of a house in Bengaluru based on its "
    "location, size, and number of rooms."
)

with st.sidebar:
    st.header("About")
    st.write(
        f"**Model:** {meta['model_name']}\n\n"
        f"**Test R²:** {meta['test_r2']}\n\n"
        f"**Test MAE:** {meta['test_mae_lakhs']} lakh INR\n\n"
        f"**Test MAPE:** {meta['test_mape_pct']}%"
    )
    st.caption(
        "Trained on the classic Bengaluru house price dataset with "
        "location-aware outlier removal and cross-validated model selection."
    )

st.subheader("Enter property details")

col1, col2 = st.columns(2)

with col1:
    location = st.selectbox(
        "Location",
        options=meta["locations"],
        index=meta["locations"].index("other")
        if "other" in meta["locations"]
        else 0,
    )
    bedrooms = st.number_input(
        "Bedrooms (BHK)",
        min_value=int(meta["bedrooms_min"]),
        max_value=int(meta["bedrooms_max"]),
        value=2,
        step=1,
    )

with col2:
    total_sqft = st.number_input(
        "Total area (sqft)",
        min_value=float(meta["total_sqft_min"]),
        max_value=float(meta["total_sqft_max"]),
        value=1200.0,
        step=50.0,
    )
    bath = st.number_input(
        "Bathrooms",
        min_value=int(meta["bath_min"]),
        max_value=int(meta["bath_max"]),
        value=2,
        step=1,
    )

st.divider()

if st.button("Predict price", type="primary", use_container_width=True):
    input_df = pd.DataFrame(
        [
            {
                "location": location,
                "total_sqft": total_sqft,
                "bath": bath,
                "bedrooms": bedrooms,
            }
        ]
    )
    prediction = model.predict(input_df)[0]
    prediction = max(prediction, 0)  # guard against negative extrapolation

    price_rupees = prediction * 100_000
    price_per_sqft = price_rupees / total_sqft if total_sqft > 0 else 0

    st.success(f"### Estimated price: ₹ {prediction:,.2f} lakh")
    st.caption(
        f"That is approximately ₹ {price_rupees:,.0f} "
        f"(₹ {price_per_sqft:,.0f} per sqft)."
    )
    st.caption(
        "This is a statistical estimate based on historical listings and may "
        "differ from actual market prices, which also depend on amenities, "
        "floor, age of the property, and other factors not captured here."
    )

st.divider()
st.caption(
    "Data source: Bengaluru House Price dataset. "
    "Built with scikit-learn + Streamlit."
)
