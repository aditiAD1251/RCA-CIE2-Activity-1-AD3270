"""RCA CIE Activity-6: deployment of the Activity 2 Logistic Regression model (AD3270)."""
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_FILE = "Womens Clothing E-Commerce Reviews.csv"
FEATURES = ["Age", "Rating", "Positive Feedback Count"]
TARGET = "Recommended IND"
# Chosen on the validation set in the notebook
BEST_C, THRESHOLD = 0.01, 0.62

st.set_page_config(page_title="Clothing Review Recommendation", page_icon="👗")


@st.cache_resource
def train():
    df = pd.read_csv(DATA_FILE)
    X_fit, X_test, y_fit, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.20, random_state=42, stratify=df[TARGET])
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=BEST_C, max_iter=2000)),
    ])
    # Match the notebook's row order (train then validation)
    X_train, X_val, y_train, y_val = train_test_split(
        X_fit, y_fit, test_size=0.25, random_state=42, stratify=y_fit)
    model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
    return model, X_test, y_test


model, X_test, y_test = train()

st.title("Will this customer recommend the product?")
st.caption("RCA project · Logistic Regression · Roll No. AD3270")

predict_tab, performance_tab, about_tab = st.tabs(["Predict", "Performance", "About"])

with predict_tab:
    age = st.number_input("Customer age", 18, 99, 28)
    rating = st.slider("Rating", 1, 5, 5)
    feedback = st.number_input("Positive feedback count", 0, 150, 2)
    row = pd.DataFrame([[age, rating, feedback]], columns=FEATURES)
    probability = model.predict_proba(row)[0, 1]
    st.metric("Probability of recommendation", f"{probability:.1%}")
    if probability >= THRESHOLD:
        st.success("Prediction: Recommended")
    else:
        st.error("Prediction: Not recommended")
    st.caption(f"Decision threshold: {THRESHOLD}")

with performance_tab:
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= THRESHOLD).astype(int)
    st.table(pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
        "Test result": [f"{v:.4f}" for v in (
            accuracy_score(y_test, pred), precision_score(y_test, pred),
            recall_score(y_test, pred), f1_score(y_test, pred),
            roc_auc_score(y_test, prob))],
    }))
    st.subheader("Confusion matrix")
    names = ["Not recommended", "Recommended"]
    st.table(pd.DataFrame(confusion_matrix(y_test, pred),
                          index=[f"Actual: {n}" for n in names],
                          columns=[f"Predicted: {n}" for n in names]))

with about_tab:
    st.write("Predicts `Recommended IND` from age, rating and positive feedback "
             "count, using the Women's Clothing E-Commerce Reviews dataset.")
    st.write("Limitations: only three features, imbalanced classes, and rating is "
             "very closely tied to recommendation. Associations are not causes.")
