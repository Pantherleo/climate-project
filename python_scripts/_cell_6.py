import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Bidirectional

# ----------------- Load Data -----------------
df = pd.read_csv(r'C:\Users\ASUS\Desktop\New folder (2)\delhi_aqi.csv')
df['date'] = pd.to_datetime(df['date'])

# ----------------- Feature Engineering -----------------
def create_features(df, lags=60):
    df = df.sort_values(by=['date'])
    for lag in range(1, lags + 1):
        df[f'lag_{lag}'] = df['pm2_5'].shift(lag)
    df['rolling_mean'] = df['pm2_5'].rolling(window=14, min_periods=1).mean()
    df['rolling_std'] = df['pm2_5'].rolling(window=14, min_periods=1).std()
    df['month'] = df['date'].dt.month
    df['dayofweek'] = df['date'].dt.dayofweek
    return df.dropna()

def create_lstm_sequences(data, seq_length):
    Xs, ys = [], []
    for i in range(len(data) - seq_length):
        Xs.append(data[i:i+seq_length])
        ys.append(data[i+seq_length, 0])
    return np.array(Xs), np.array(ys)

# ----------------- Training Function -----------------
def train_and_predict_hybrid_bilstm(future_date):
    df_city = df.groupby('date')[['pm2_5']].mean().reset_index()
    df_city = create_features(df_city)

    X = df_city.drop(columns=['date', 'pm2_5'])
    y = df_city['pm2_5']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # Scaling
    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))

    # ----------------- Train XGBoost -----------------
    xgb_model = xgb.XGBRegressor(
        n_estimators=500, max_depth=10, learning_rate=0.05,
        colsample_bytree=0.8, subsample=0.8, random_state=42
    )
    xgb_model.fit(X_train_scaled, y_train)

    # ----------------- BiLSTM -----------------
    SEQ_LENGTH = 60
    X_lstm, y_lstm = create_lstm_sequences(X_train_scaled, SEQ_LENGTH)
    X_lstm_test, y_lstm_test = create_lstm_sequences(X_test_scaled, SEQ_LENGTH)

    model = Sequential([
        Bidirectional(LSTM(64, activation='relu', return_sequences=False), input_shape=(SEQ_LENGTH, X_lstm.shape[2])),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_lstm, y_lstm, epochs=30, batch_size=16, verbose=1)

    # ----------------- Predictions -----------------
    xgb_preds = xgb_model.predict(X_test_scaled)
    lstm_preds_scaled = model.predict(X_lstm_test)
    lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled)
    y_test_inv = y_test.values[-len(lstm_preds):]

    hybrid_preds = (xgb_preds[-len(lstm_preds):] + lstm_preds.flatten()) / 2

    # ----------------- Metrics -----------------
    def metrics(y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true, y_pred)
        return mse, mae, rmse, r2, mape

    mse_h, mae_h, rmse_h, r2_h, mape_h = metrics(y_test_inv, hybrid_preds)

    print("\n📊 Hybrid BiLSTM + XGBoost Results:")
    print(f"MSE  : {mse_h:.4f}")
    print(f"MAE  : {mae_h:.4f}")
    print(f"RMSE : {rmse_h:.4f}")
    print(f"R²   : {r2_h:.4f}")
    print(f"MAPE : {mape_h*100:.2f}%")

    # ----------------- Visualization -----------------
    plt.figure(figsize=(12, 6))
    plt.plot(y_test.values, label='Actual', color='black')
    plt.plot(hybrid_preds, label='Hybrid (BiLSTM + XGB)', linestyle='dashed', color='green')
    plt.legend()
    plt.title('PM2.5 Predictions vs Actual (Hybrid BiLSTM + XGBoost)')
    plt.show()

# Example run
train_and_predict_hybrid_bilstm('2025-10-20')
