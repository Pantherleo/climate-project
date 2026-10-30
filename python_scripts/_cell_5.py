import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv(r'C:\Users\ASUS\Desktop\New folder (2)\delhi_aqi.csv')
df['date'] = pd.to_datetime(df['date'])

# Feature Engineering: Creating lag features and trend correction
def create_features(df, lags=60):
    df = df.sort_values(by=['date'])
    for lag in range(1, lags + 1):
        df[f'lag_{lag}'] = df['pm2_5'].shift(lag)
    df['rolling_mean'] = df['pm2_5'].rolling(window=14, min_periods=1).mean()
    df['rolling_std'] = df['pm2_5'].rolling(window=14, min_periods=1).std()
    df['month'] = df['date'].dt.month
    df['dayofweek'] = df['date'].dt.dayofweek
    df = df.dropna()
    return df

# Prepare dataset for LSTM
def create_lstm_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:i+seq_length]
        y = data[i+seq_length, 0]  # pm2_5 target
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

# Function to train models and make predictions
def train_and_predict_hybrid(future_date):
    df_city = df.copy()
    df_city = df_city.groupby('date')[['pm2_5']].mean().reset_index()
    df_city = create_features(df_city)
    
    # Splitting data
    X = df_city.drop(columns=['date', 'pm2_5'])
    y = df_city['pm2_5']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Scaling features
    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))
    
    # Train XGBoost model
    xgb_model = xgb.XGBRegressor(
        n_estimators=500, 
        max_depth=10, 
        learning_rate=0.05, 
        colsample_bytree=0.8, 
        subsample=0.8, 
        random_state=42
    )
    xgb_model.fit(X_train_scaled, y_train)
    
    # Prepare LSTM sequences
    SEQ_LENGTH = 60
    X_lstm, y_lstm = create_lstm_sequences(X_train_scaled, SEQ_LENGTH)
    X_lstm_test, y_lstm_test = create_lstm_sequences(X_test_scaled, SEQ_LENGTH)
    
    # Train LSTM model
    lstm_model = Sequential([
        LSTM(50, activation='relu', input_shape=(SEQ_LENGTH, X_lstm.shape[2])),
        Dense(1)
    ])
    lstm_model.compile(optimizer='adam', loss='mse')
    lstm_model.fit(X_lstm, y_lstm, epochs=30, batch_size=16, verbose=1)
    
    # Predictions
    xgb_preds = xgb_model.predict(X_test_scaled)
    lstm_preds_scaled = lstm_model.predict(X_lstm_test)
    lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled)
    y_test_inv = y_test.values[-len(lstm_preds):]  # match sequence length
    
    # Combine predictions (Hybrid)
    hybrid_preds = (xgb_preds[-len(lstm_preds):] + lstm_preds.flatten()) / 2
    
    # --- Calculate Metrics ---
    mse_xgb = mean_squared_error(y_test, xgb_preds)
    mae_xgb = mean_absolute_error(y_test, xgb_preds)
    rmse_xgb = np.sqrt(mse_xgb)
    r2_xgb = r2_score(y_test, xgb_preds)
    
    mse_lstm = mean_squared_error(y_test_inv, lstm_preds)
    mae_lstm = mean_absolute_error(y_test_inv, lstm_preds)
    rmse_lstm = np.sqrt(mse_lstm)
    r2_lstm = r2_score(y_test_inv, lstm_preds)
    
    mse_hybrid = mean_squared_error(y_test_inv, hybrid_preds)
    mae_hybrid = mean_absolute_error(y_test_inv, hybrid_preds)
    rmse_hybrid = np.sqrt(mse_hybrid)
    r2_hybrid = r2_score(y_test_inv, hybrid_preds)
    
    # --- Future Prediction ---
    future_date = pd.to_datetime(future_date)
    latest_data = X.iloc[-SEQ_LENGTH:].copy()
    latest_data_scaled = scaler_x.transform(latest_data)
    
    xgb_future_pred = xgb_model.predict(latest_data_scaled[-1:].reshape(1, -1))[0]
    lstm_future_pred = lstm_model.predict(latest_data_scaled.reshape(1, SEQ_LENGTH, latest_data_scaled.shape[1]))[0][0]
    hybrid_future_pred = (xgb_future_pred + scaler_y.inverse_transform(np.array([[lstm_future_pred]]))[0][0]) / 2
    
    # --- Visualization ---
    plt.figure(figsize=(12, 6))
    plt.plot(y_test.values, label='Actual PM2.5', color='black')
    plt.plot(xgb_preds, label='XGBoost Predictions', linestyle='dashed', color='blue')
    plt.plot(lstm_preds, label='LSTM Predictions', linestyle='dashed', color='red')
    plt.plot(np.arange(len(y_test)-len(hybrid_preds), len(y_test)), hybrid_preds, label='Hybrid Predictions', linestyle='dotted', color='green')
    plt.legend()
    plt.title('PM2.5 Predictions vs Actual for Delhi')
    plt.xlabel('Days')
    plt.ylabel('PM2.5')
    plt.grid()
    plt.show()
    
    # --- Return All Results ---
    return {
        "Future Date": future_date.strftime('%Y-%m-%d'),
        "Predicted PM2.5": round(hybrid_future_pred, 2),
        "Metrics": {
            "XGBoost": {"MSE": mse_xgb, "MAE": mae_xgb, "RMSE": rmse_xgb, "R²": r2_xgb},
            "LSTM": {"MSE": mse_lstm, "MAE": mae_lstm, "RMSE": rmse_lstm, "R²": r2_lstm},
            "Hybrid": {"MSE": mse_hybrid, "MAE": mae_hybrid, "RMSE": rmse_hybrid, "R²": r2_hybrid}
        }
    }

# Example usage
if __name__ == "__main__":
    future_date = input("Enter future date (YYYY-MM-DD): ")
    result = train_and_predict_hybrid(future_date)
    print("\n✅ Prediction & Performance Summary:")
    print(result)
