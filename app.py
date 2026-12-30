from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="House Price Estimator", page_icon="🏠", layout="wide")

FEATURES = ["Gr Liv Area", "Overall Qual", "Year Built"]
TARGET = "SalePrice"


@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / "AmesHousing.csv")
    return df[FEATURES + [TARGET]].dropna()


@st.cache_resource
def train():
    data = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.20, random_state=42)
    single = LinearRegression().fit(X_train[["Overall Qual"]], y_train)
    multiple = LinearRegression().fit(X_train, y_train)
    preds = {
        "Training-mean baseline": np.full(len(y_test), y_train.mean()),
        "Single feature (Overall Qual)": single.predict(X_test[["Overall Qual"]]),
        "Multiple features": multiple.predict(X_test),
    }
    rows = {name: {"MAE": mean_absolute_error(y_test, p),
                   "RMSE": np.sqrt(mean_squared_error(y_test, p)),
                   "R²": r2_score(y_test, p)} for name, p in preds.items()}
    return multiple, pd.DataFrame(rows).T, X_train, y_test, preds["Multiple features"]


data = load_data()
model, results, X_train, y_test, y_pred = train()

st.title("🏠 House Price Estimator")
st.caption("RCA project: Multiple Linear Regression on the Ames Housing dataset | Roll No. AD3270")

tab1, tab2, tab3, tab4 = st.tabs(["Predict", "Model performance", "Data", "About"])

with tab1:
    med = X_train.median()
    area = st.number_input("Above-ground living area (sq ft)",
                           int(data["Gr Liv Area"].min()), int(data["Gr Liv Area"].max()),
                           int(med["Gr Liv Area"]))
    qual = st.slider("Overall quality (1-10)", 1, 10, int(med["Overall Qual"]))
    year = st.slider("Year built", int(data["Year Built"].min()),
                     int(data["Year Built"].max()), int(med["Year Built"]))
    if st.button("Estimate price", type="primary"):
        price = model.predict(pd.DataFrame([[area, qual, year]], columns=FEATURES))[0]
        if price > 0:
            st.success(f"Estimated sale price: ${price:,.0f}")
        else:
            st.warning("The linear model gives a non-positive price for this combination, "
                       "so no reliable estimate is available.")
    st.info("An estimate for initial valuation only, not a guaranteed market value.")

with tab2:
    st.subheader("Test set results (20% hold-out)")
    st.dataframe(results.style.format({"MAE": "${:,.0f}", "RMSE": "${:,.0f}", "R²": "{:.3f}"}))
    st.subheader("Regression equation")
    terms = " ".join(f"+ ({c:,.2f} × {f})" for f, c in zip(FEATURES, model.coef_))
    st.code(f"SalePrice = {model.intercept_:,.2f} {terms}", language=None)
    left, right = st.columns(2)
    fig, ax = plt.subplots()
    ax.scatter(y_test, y_pred, alpha=0.5)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    ax.set(title="Predicted vs actual", xlabel="Actual (USD)", ylabel="Predicted (USD)")
    left.pyplot(fig)
    fig, ax = plt.subplots()
    ax.scatter(y_pred, y_test - y_pred, alpha=0.5)
    ax.axhline(0, color="red", linestyle="--")
    ax.set(title="Residuals vs predicted", xlabel="Predicted (USD)", ylabel="Residual (USD)")
    right.pyplot(fig)

with tab3:
    st.write(f"{len(data):,} house sales used.")
    st.dataframe(data.head(20))
    st.subheader("Correlation matrix")
    st.dataframe(data.corr().style.format("{:.2f}"))

with tab4:
    st.markdown("""
**Problem:** estimate a house's sale price to support an initial property valuation.

**Inputs:** living area, overall quality, year built. **Target:** SalePrice (USD).

**Limitations:** location, renovations and market conditions are not included,
and a linear model may miss non-linear relationships.
""")
