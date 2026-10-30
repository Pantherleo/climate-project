import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Conv1D, Flatten, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ✅ Load dataset
df = pd.read_csv(r"C:\Users\ASUS\Desktop\New folder (2)\delhi_aqi.csv")
df['date'] = pd.to_datetime(df['date'])

# ✅ Define a safe MAPE function
def safe_mape(y_true, y_pred):
    """Mean Absolute Percentage Error that ignores zeros in y_true."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0  # avoid division by zero
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# ✅ Create sequences for LSTM input
def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:i+seq_length]
        y = data[i+seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

# ✅ Main model training function
def train_and_predict_models():
    df_city = df.copy()
    df_city = df_city.groupby('date')[['pm2_5']].mean().reset_index()
    df_city.set_index('date', inplace=True)
    
    # Scaling
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df_city[['pm2_5']])
    SEQ_LENGTH = 14
    X, y = create_sequences(data_scaled, SEQ_LENGTH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # LSTM Model
    lstm_model = Sequential([
        LSTM(50, activation='relu', input_shape=(SEQ_LENGTH, 1)),
        Dense(1)
    ])
    lstm_model.compile(optimizer='adam', loss='mse')
    lstm_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=1)
    lstm_predictions = lstm_model.predict(X_test)
    
    # BiLSTM Model
    bilstm_model = Sequential([
        Bidirectional(LSTM(50, activation='relu', return_sequences=True), input_shape=(SEQ_LENGTH, 1)),
        Bidirectional(LSTM(50)),
        Dense(1)
    ])
    bilstm_model.compile(optimizer='adam', loss='mse')
    bilstm_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=1)
    bilstm_predictions = bilstm_model.predict(X_test)
    
    # ConvLSTM Model
    convlstm_model = Sequential([
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(SEQ_LENGTH, 1)),
        Flatten(),
        Dense(50, activation='relu'),
        Dense(1)
    ])
    convlstm_model.compile(optimizer='adam', loss='mse')
    convlstm_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=1)
    convlstm_predictions = convlstm_model.predict(X_test)
    
    # ✅ Inverse transform predictions and true values
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
    lstm_inv = scaler.inverse_transform(lstm_predictions)
    bilstm_inv = scaler.inverse_transform(bilstm_predictions)
    convlstm_inv = scaler.inverse_transform(convlstm_predictions)
    
    # ✅ Compute metrics on original (non-scaled) data
    metrics = []
    for name, pred in zip(
        ["LSTM", "BiLSTM", "ConvLSTM"],
        [lstm_inv, bilstm_inv, convlstm_inv]
    ):
        mae = mean_absolute_error(y_test_inv, pred)
        mse = mean_squared_error(y_test_inv, pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_inv, pred)
        mape = safe_mape(y_test_inv, pred)
        metrics.append([name, mae, mse, rmse, r2, mape])
    
    # ✅ Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(y_test_inv, label='Actual PM2.5', color='black')
    plt.plot(lstm_inv, label='LSTM Predictions', linestyle='dashed', color='blue')
    plt.plot(bilstm_inv, label='BiLSTM Predictions', linestyle='dashed', color='red')
    plt.plot(convlstm_inv, label='ConvLSTM Predictions', linestyle='dashed', color='green')
    plt.legend()
    plt.title('LSTM vs BiLSTM vs ConvLSTM PM2.5 Predictions for Delhi')
    plt.xlabel('Days')
    plt.ylabel('PM2.5')
    plt.grid()
    plt.show()
    
    # ✅ Display metrics neatly
    metrics_df = pd.DataFrame(metrics, columns=["Model", "MAE", "MSE", "RMSE", "R2 Score", "MAPE"])
    print("\n📊 Model Performance Comparison:")
    print(metrics_df.round(4))

# Example usage
if __name__ == "__main__":
    train_and_predict_models()
