import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="House Price Estimator", page_icon="🏠", layout="centered")

FEATURES = ["Gr Liv Area", "Overall Qual", "Year Built"]
TARGET = "SalePrice"

@st.cache_data

def load_data():
    df = pd.read_csv("AmesHousing.csv")
    return df[FEATURES + [TARGET]].dropna().copy()

@st.cache_resource

def train_model():
    data = load_data()
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, predictions),
        "RMSE": mean_squared_error(y_test, predictions) ** 0.5,
        "R2": r2_score(y_test, predictions),
    }
    return model, data, metrics

st.title("🏠 House Price Estimator")
st.write(
    "Estimate a house's sale price using a Multiple Linear Regression model "
    "trained on the Ames Housing dataset."
)
st.info(
    "Enter the house's above-ground living area, overall quality rating, and year built. "
    "The result is an estimate, not a guaranteed market value."
)

try:
    model, data, metrics = train_model()
except Exception as exc:
    st.error("The dataset could not be loaded. Make sure AmesHousing.csv is in the same GitHub repository as app.py.")
    st.stop()

st.subheader("Enter house details")
col1, col2 = st.columns(2)
with col1:
    living_area = st.number_input(
        "Above-ground living area (sq. ft.)",
        min_value=int(data["Gr Liv Area"].min()),
        max_value=int(data["Gr Liv Area"].max()),
        value=int(data["Gr Liv Area"].median()),
        step=10,
    )
    year_built = st.number_input(
        "Year built",
        min_value=int(data["Year Built"].min()),
        max_value=int(data["Year Built"].max()),
        value=int(data["Year Built"].median()),
        step=1,
    )
with col2:
    quality = st.slider(
        "Overall quality (1 = Very Poor, 10 = Very Excellent)",
        min_value=1,
        max_value=10,
        value=int(data["Overall Qual"].median()),
    )

if st.button("Predict Sale Price", type="primary", use_container_width=True):
    new_house = pd.DataFrame(
        [[living_area, quality, year_built]], columns=FEATURES
    )
    predicted_price = float(model.predict(new_house)[0])
    st.success(f"Estimated Sale Price: ${predicted_price:,.2f}")
    st.caption("This estimate is based only on the three inputs used by the model.")

with st.expander("Model performance on the held-out test set"):
    st.metric("R² score", f"{metrics['R2']:.3f}")
    st.metric("Mean Absolute Error (MAE)", f"${metrics['MAE']:,.2f}")
    st.metric("Root Mean Squared Error (RMSE)", f"${metrics['RMSE']:,.2f}")
    st.caption("The model is trained with the same 80:20 split and random_state=42 as the notebook.")

st.divider()
st.caption("RCA – Multiple Linear Regression | Ames Housing Dataset")
