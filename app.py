import json
import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parent
MODEL_FILENAME = "superkart_pipeline.joblib"


@st.cache_resource
def load_model():
    """Load the registered model from Hugging Face, with a local fallback."""
    model_repo_id = os.getenv("HF_MODEL_REPO_ID")
    token = os.getenv("HF_TOKEN")
    if model_repo_id:
        model_path = hf_hub_download(
            repo_id=model_repo_id,
            filename=MODEL_FILENAME,
            token=token,
        )
    else:
        model_path = ROOT / "artifacts" / MODEL_FILENAME
    return joblib.load(model_path)


st.set_page_config(page_title="SuperKart Sales Forecast")
st.title("SuperKart Sales Forecast")
st.caption("Predict product-store sales using the registered Random Forest pipeline.")

with st.form("forecast_form"):
    product_weight = st.number_input("Product Weight", min_value=0.1, value=12.5)
    sugar_content = st.selectbox(
        "Product Sugar Content", ["Low Sugar", "Regular", "No Sugar"]
    )
    allocated_area = st.number_input(
        "Product Allocated Area", min_value=0.0, max_value=1.0, value=0.08
    )
    product_type = st.selectbox(
        "Product Type",
        [
            "Baking Goods", "Bread", "Breakfast", "Canned", "Dairy",
            "Frozen Foods", "Fruits and Vegetables", "Hard Drinks",
            "Health and Hygiene", "Household", "Meat", "Others",
            "Seafood", "Snack Foods", "Soft Drinks", "Starchy Foods",
        ],
    )
    product_mrp = st.number_input("Product MRP", min_value=0.0, value=150.0)
    store_id = st.text_input("Store ID", value="OUT001")
    establishment_year = st.number_input(
        "Store Establishment Year", min_value=1900, max_value=2100, value=2005
    )
    store_size = st.selectbox("Store Size", ["Small", "Medium", "High"])
    city_type = st.selectbox("Store Location City Type", ["Tier 1", "Tier 2", "Tier 3"])
    store_type = st.selectbox(
        "Store Type",
        ["Departmental Store", "Supermarket Type1", "Supermarket Type2", "Food Mart"],
    )
    submitted = st.form_submit_button("Predict Sales")

if submitted:
    input_data = pd.DataFrame(
        [
            {
                "Product_Weight": product_weight,
                "Product_Sugar_Content": sugar_content,
                "Product_Allocated_Area": allocated_area,
                "Product_Type": product_type,
                "Product_MRP": product_mrp,
                "Store_Id": store_id,
                "Store_Establishment_Year": int(establishment_year),
                "Store_Size": store_size,
                "Store_Location_City_Type": city_type,
                "Store_Type": store_type,
                "Store_Age": pd.Timestamp.now().year - int(establishment_year),
            }
        ]
    )
    try:
        prediction = load_model().predict(input_data)[0]
        st.metric("Predicted Product-Store Sales", f"{prediction:,.2f}")
        with st.expander("Model input dataframe"):
            st.dataframe(input_data)
    except Exception as error:
        st.error(f"Prediction failed: {error}")
