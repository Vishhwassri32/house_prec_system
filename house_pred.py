import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠"
)

st.title("🏠 House Price Prediction")

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("lucknow_hosuing_prices - Main File.csv")
X = df[["area_sq_ft", "bhk", "bathrooms"]]
y = df["price_lakh"]

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -------------------------------
# Train Model
# -------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------
# Evaluate Model
# -------------------------------
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
st.sidebar.title("Model Performance")
st.sidebar.metric("MAE", f"{mae:.2f}")
st.sidebar.metric("RMSE", f"{rmse:.2f}")
st.sidebar.metric("R² Score", f"{r2:.2f}")
st.subheader("Predict House Price")
area = st.number_input("Area (sq ft)", 500, 10000, 1200)
bhk = st.number_input("BHK", 1, 10, 2)
bathrooms = st.number_input("Bathrooms", 1, 10, 2)
if st.button("Predict Price"):
    prediction = model.predict([[area, bhk, bathrooms]])
    st.success(f"Predicted House Price: ₹ {prediction[0]:.2f} Lakhs")
    