"""Titanic survival predictor (practice project)."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource  # load the model once, not on every slider move
def load_model():
    return joblib.load(Path(__file__).parent / "model.joblib")


bundle = load_model()

st.title("🚢 Titanic Survival Predictor")
st.write("Choose a passenger's details. The prediction updates as you move the controls.")

# Limits match the range of the data the model learned from
pclass = st.select_slider("Passenger class", options=[1, 2, 3], value=3)
sex = st.radio("Sex", ["male", "female"], horizontal=True)
age = st.slider("Age (years)", 1, 80, 28)
sibsp = st.slider("Siblings or spouses aboard", 0, 8, 0)
parch = st.slider("Parents or children aboard", 0, 6, 0)
fare = st.slider("Ticket fare (1912 GBP)", 0.0, 513.0, 14.0, step=0.5)

# Check for unusual combinations
if pclass != 1 and fare > 100:
    st.warning("This fare is unusually high for 2nd or 3rd class, so treat the result with care.")
if age < 12 and sibsp == 0 and parch == 0:
    st.warning("A young child with no family aboard is unusual in this data.")

# Build the input in the same feature order used in training
values = {"Pclass": pclass, "Sex": 1 if sex == "female" else 0, "Age": age,
          "SibSp": sibsp, "Parch": parch, "Fare": fare}
row = pd.DataFrame([values])[bundle["features"]]

probability = bundle["model"].predict_proba(row)[0, 1]
prediction = bundle["model"].predict(row)[0]

st.subheader("Prediction")
if prediction == 1:
    st.success("Likely to survive")
else:
    st.error("Unlikely to survive")
st.metric("Survival rate among similar training passengers", f"{probability:.0%}")
st.progress(float(probability))

st.caption(f"Decision tree, {bundle['accuracy']:.1%} accurate on 179 unseen passengers. "
           "A practice model, not a fact about any person. No data you enter is saved by this app.")
