import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

# ---------------------------------------------------
# PATHS
# ---------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

df = pd.read_csv(
    os.path.join(
        BASE_DIR,
        "..",
        "data",
        "processed",
        "cleaned_car_price.csv"
    )
)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = joblib.load(
    os.path.join(
        BASE_DIR,
        "..",
        "models",
        "random_forest_model.pkl"
    )
)

# ---------------------------------------------------
# LOAD CSS
# ---------------------------------------------------

with open(
    os.path.join(BASE_DIR, "style.css")
) as f:

    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.markdown("""
<div class="header">

<h1>🚗 Car Price Prediction</h1>

<p>
Predict Car Price using Random Forest Regressor
</p>

</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------

st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    year = st.slider(
        "Year",
        int(df.Year.min()),
        int(df.Year.max()),
        2020
    )

    engine_size = st.slider(
        "Engine Size",
        float(df.Engine_Size.min()),
        float(df.Engine_Size.max()),
        2.0
    )

    mileage = st.slider(
        "Mileage",
        int(df.Mileage.min()),
        int(df.Mileage.max()),
        50000
    )

with col2:

    doors = st.slider(
        "Doors",
        int(df.Doors.min()),
        int(df.Doors.max()),
        4
    )

    owner_count = st.slider(
        "Owner Count",
        int(df.Owner_Count.min()),
        int(df.Owner_Count.max()),
        1
    )

st.markdown(
    '</div>',
    unsafe_allow_html=True
)


# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

if st.button("Predict Price"):

    input_data = np.array([[
        year,
        engine_size,
        mileage,
        doors,
        owner_count
    ]])

    prediction = model.predict(
        input_data
    )[0]

    st.markdown(f"""
    <div class="prediction-box">

    Predicted Price

    <br><br>

    ${prediction:,.2f}

    </div>
    """, unsafe_allow_html=True)