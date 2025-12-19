import streamlit as st
import joblib
import pandas as pd
import os

st.title(" Real Estate Investment Advisor - FIXED VERSION")

# Load models
base_path = os.path.dirname(__file__)
clf = joblib.load(os.path.join(base_path, "..", "models", "good_investment_model.pkl"))
reg = joblib.load(os.path.join(base_path, "..", "models", "future_price_model.pkl"))

# Load the exact training feature structure
template_path = os.path.join(base_path, "..", "data", "cleaned_data.csv")
template_df = pd.read_csv(template_path)

model_features = template_df.drop(
    ["Good_Investment", "Future_Price_5Y"], axis=1
).columns

st.subheader("Enter Property Details")

size = st.number_input("Size in SqFt", 400, 6000)
bhk = st.number_input("BHK", 1, 10)
price = st.number_input("Current Price (Lakhs)", 10, 5000)
schools = st.number_input("Nearby Schools", 0, 20)
hospitals = st.number_input("Nearby Hospitals", 0, 20)
parking = st.number_input("Parking Spaces", 0, 5)

if st.button("Predict"):

    # CREATE FULL FEATURE ROW (AUTO MATCHES MODEL)
    user_full = pd.DataFrame(
        [[0] * len(model_features)],
        columns=model_features
    )

    # ✅ FILL ONLY THE MAIN INPUTS
    if "Size_in_SqFt" in user_full.columns:
        user_full["Size_in_SqFt"] = size
    if "BHK" in user_full.columns:
        user_full["BHK"] = bhk
    if "Price_in_Lakhs" in user_full.columns:
        user_full["Price_in_Lakhs"] = price
    if "Nearby_Schools" in user_full.columns:
        user_full["Nearby_Schools"] = schools
    if "Nearby_Hospitals" in user_full.columns:
        user_full["Nearby_Hospitals"] = hospitals
    if "Parking_Space" in user_full.columns:
        user_full["Parking_Space"] = parking

    #  SAFE PREDICTION (NO FEATURE ERROR POSSIBLE)
    invest = clf.predict(user_full)[0]
    future_price = reg.predict(user_full)[0]

    if invest == 1:
        st.success(" This is a Good Investment")
    else:
        st.error(" This is NOT a Good Investment")

    st.info(f" Estimated Price After 5 Years: ₹ {future_price:.2f} Lakhs")
