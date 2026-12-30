from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

st.title("🏠 House Price Prediction")
st.caption("Multiple Linear Regression")

files = sorted(Path(__file__).parent.rglob("*.csv"))
if not files:
    st.error("No CSV file found. Add your dataset to the GitHub repo.")
    st.stop()
path = st.sidebar.selectbox("Dataset", files, format_func=lambda p: p.name)
df = pd.read_csv(path)

numeric = df.select_dtypes("number").columns.tolist()
if not numeric:
    st.error("This dataset has no numeric column to predict.")
    st.stop()
guess = next((i for i, c in enumerate(numeric) if "price" in c.lower()), len(numeric) - 1)
target = st.sidebar.selectbox("Column to predict", numeric, index=guess)
df = df.dropna(subset=[target])

# Skip ID-like columns and text columns with too many different values
options = [c for c in df.columns if c != target and df[c].notna().any()
           and c.lower() not in ("id", "unnamed: 0")
           and (c in numeric or df[c].nunique() <= 100)]
features = st.sidebar.multiselect("Input columns", options, default=options)
if not features:
    st.warning("Choose at least one input column.")
    st.stop()

num = [c for c in features if c in numeric]
cat = [c for c in features if c not in num]
model = make_pipeline(
    ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), cat),
    ]),
    LinearRegression(),
)
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df[target], test_size=0.2, random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)

st.subheader("Enter house details")
values = {}
with st.form("inputs"):
    for c in features:
        if c in num:
            median = df[c].median()
            values[c] = st.number_input(c, value=0.0 if np.isnan(median) else float(median))
        else:
            values[c] = st.selectbox(c, sorted(df[c].dropna().unique(), key=str))
    submitted = st.form_submit_button("Predict price")

if submitted:
    result = model.predict(pd.DataFrame([values]))[0]
    st.success(f"Predicted {target}: {result:,.2f}")

st.subheader("Model performance (20% test data)")
a, b = st.columns(2)
a.metric("R² score", f"{r2_score(y_test, pred):.3f}")
b.metric("Mean absolute error", f"{mean_absolute_error(y_test, pred):,.2f}")

st.subheader("Dataset preview")
st.dataframe(df.head(20))
