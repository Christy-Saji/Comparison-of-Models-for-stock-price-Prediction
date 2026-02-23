import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")

st.title("📈 Reliance Stock Price Forecasting")
st.subheader("Comparison of LSTM, GRU, XGBoost & Random Forest")

data = joblib.load("models/saved_models.pkl")

results = data["Results"]
predictions = data["Predictions"]
test_dates = data["Test_Dates"]
test_close = data["Test_Close"]

# --------- METRICS TABLE ---------
st.write("## 📊 Model Comparison")

comparison_df = pd.DataFrame(results).T
comparison_df.columns = ["RMSE", "MAE", "MAPE"]

st.dataframe(comparison_df)

# Highlight best model
best_model = comparison_df["RMSE"].idxmin()
st.success(f"🏆 Best Model (Lowest RMSE): {best_model}")

# --------- SELECT MODEL ---------
model_choice = st.selectbox(
    "Select Model To Visualize",
    ["LSTM", "GRU", "XGBoost", "RandomForest"]
)

pred = predictions[model_choice]

# --------- PLOT ---------
fig, ax = plt.subplots(figsize=(12,5))

ax.plot(test_dates[:len(pred)], test_close[:len(pred)], label="Actual")
ax.plot(test_dates[:len(pred)], pred, label="Predicted")

ax.set_title(f"{model_choice} Prediction vs Actual")
ax.legend()

st.pyplot(fig)
