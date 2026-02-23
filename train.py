import numpy as np
import pandas as pd
import os
import joblib

from data_loader import load_stock_data, create_lag_features
from metrics import evaluate

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense

# Create models folder
if not os.path.exists("models"):
    os.makedirs("models")

# ---------------- LOAD DATA ----------------
df = load_stock_data("RELIANCE.NS")

train_size = int(len(df) * 0.8)
train, test = df[:train_size], df[train_size:]

results = {}
predictions = {}

# ================= LSTM =================
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df[['Close']])

X, y = [], []
for i in range(60, len(scaled)):
    X.append(scaled[i-60:i])
    y.append(scaled[i])

X, y = np.array(X), np.array(y)

X_train, X_test = X[:train_size-60], X[train_size-60:]
y_train, y_test = y[:train_size-60], y[train_size-60:]

lstm_model = Sequential()
lstm_model.add(LSTM(50, input_shape=(X_train.shape[1],1)))
lstm_model.add(Dense(1))
lstm_model.compile(optimizer='adam', loss='mse')

lstm_model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

lstm_pred = lstm_model.predict(X_test)
lstm_pred = scaler.inverse_transform(lstm_pred)

rmse, mae, mape = evaluate(
    test['Close'].values[-len(lstm_pred):],
    lstm_pred.flatten()
)

results["LSTM"] = (rmse, mae, mape)
predictions["LSTM"] = lstm_pred.flatten()

# ================= GRU =================
gru_model = Sequential()
gru_model.add(GRU(50, input_shape=(X_train.shape[1],1)))
gru_model.add(Dense(1))
gru_model.compile(optimizer='adam', loss='mse')

gru_model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=0)

gru_pred = gru_model.predict(X_test)
gru_pred = scaler.inverse_transform(gru_pred)

rmse, mae, mape = evaluate(
    test['Close'].values[-len(gru_pred):],
    gru_pred.flatten()
)

results["GRU"] = (rmse, mae, mape)
predictions["GRU"] = gru_pred.flatten()

# ================= XGBOOST =================
df_lag = create_lag_features(df)

X_lag = df_lag.drop(['Date', 'Close'], axis=1)
y_lag = df_lag['Close']

X_train_lag, X_test_lag = X_lag[:train_size-10], X_lag[train_size-10:]
y_train_lag, y_test_lag = y_lag[:train_size-10], y_lag[train_size-10:]

xgb_model = xgb.XGBRegressor(n_estimators=200)
xgb_model.fit(X_train_lag, y_train_lag)

xgb_pred = xgb_model.predict(X_test_lag)

rmse, mae, mape = evaluate(y_test_lag, xgb_pred)

results["XGBoost"] = (rmse, mae, mape)
predictions["XGBoost"] = xgb_pred

# ================= RANDOM FOREST =================
rf_model = RandomForestRegressor(n_estimators=300, random_state=42)
rf_model.fit(X_train_lag, y_train_lag)

rf_pred = rf_model.predict(X_test_lag)

rmse, mae, mape = evaluate(y_test_lag, rf_pred)

results["RandomForest"] = (rmse, mae, mape)
predictions["RandomForest"] = rf_pred

# ---------------- SAVE ----------------
joblib.dump({
    "Results": results,
    "Predictions": predictions,
    "Test_Dates": test['Date'].values,
    "Test_Close": test['Close'].values
}, "models/saved_models.pkl")

print("Models trained successfully!")
print(results)
