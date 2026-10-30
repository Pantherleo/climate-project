import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Conv1D, Flatten, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
import warnings
warnings.filterwarnings("ignore")

# =====================
# LOAD DATA
# =====================
file_path = r'C:\Users\ASUS\Desktop\New folder (2)\delhi_aqi.csv'
df = pd.read_csv(file_path)

# Ensure proper datetime
if 'Datetime' in df.columns:
    df['Datetime'] = pd.to_datetime(df['Datetime'])
    df['date'] = pd.to_datetime(df['Datetime'].dt.date)
elif 'date' in df.columns:
    df['date'] = pd.to_datetime(df['date'])
else:
    raise KeyError("No 'Datetime' or 'date' column found in your Excel file!")

df = df.groupby('date')[['pm2_5']].mean().reset_index()
df.set_index('date', inplace=True)

# =====================
# HELPER FUNCTIONS
# =====================
def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:i+seq_length]
        y = data[i+seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    return mae, mse, rmse, r2, mape

# =====================
# TRAIN + PREDICT
# =====================
def train_and_predict_models():
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df[['pm2_5']])
    SEQ_LENGTH = 14
    X, y = create_sequences(data_scaled, SEQ_LENGTH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # --------------- LSTM ---------------
    lstm_model = Sequential([
        LSTM(64, activation='relu', input_shape=(SEQ_LENGTH, 1)),
        Dense(1)
    ])
    lstm_model.compile(optimizer='adam', loss='mse')
    lstm_model.fit(X_train, y_train, epochs=20, batch_size=16, verbose=0)
    lstm_predictions = lstm_model.predict(X_test)

    # --------------- BiLSTM ---------------
    bilstm_model = Sequential([
        Bidirectional(LSTM(64, activation='relu', return_sequences=True), input_shape=(SEQ_LENGTH, 1)),
        Bidirectional(LSTM(32, activation='relu')),
        Dense(1)
    ])
    bilstm_model.compile(optimizer='adam', loss='mse')
    bilstm_model.fit(X_train, y_train, epochs=20, batch_size=16, verbose=0)
    bilstm_predictions = bilstm_model.predict(X_test)

    # --------------- ConvLSTM (Conv1D variant) ---------------
    convlstm_model = Sequential([
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(SEQ_LENGTH, 1)),
        Flatten(),
        Dense(50, activation='relu'),
        Dense(1)
    ])
    convlstm_model.compile(optimizer='adam', loss='mse')
    convlstm_model.fit(X_train, y_train, epochs=20, batch_size=16, verbose=0)
    convlstm_predictions = convlstm_model.predict(X_test)

    # --------------- Inverse transform ---------------
    y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1))
    lstm_pred_inv = scaler.inverse_transform(lstm_predictions)
    bilstm_pred_inv = scaler.inverse_transform(bilstm_predictions)
    convlstm_pred_inv = scaler.inverse_transform(convlstm_predictions)

    # --------------- Evaluate deep learning models ---------------
    lstm_metrics = evaluate_model(y_test_inv, lstm_pred_inv)
    bilstm_metrics = evaluate_model(y_test_inv, bilstm_pred_inv)
    convlstm_metrics = evaluate_model(y_test_inv, convlstm_pred_inv)

    # --------------- Holt-Winters ---------------
    hw_model = ExponentialSmoothing(df['pm2_5'], trend='add', seasonal='add', seasonal_periods=12).fit()
    hw_forecast = hw_model.forecast(len(y_test))
    hw_metrics = evaluate_model(y_test_inv.flatten(), hw_forecast[:len(y_test_inv)])

    # --------------- ARIMA ---------------
    arima_model = ARIMA(df['pm2_5'], order=(5,1,2)).fit()
    arima_forecast = arima_model.forecast(len(y_test))
    arima_metrics = evaluate_model(y_test_inv.flatten(), arima_forecast[:len(y_test_inv)])

    # --------------- Plot comparison ---------------
    plt.figure(figsize=(12, 6))
    plt.plot(range(len(y_test_inv)), y_test_inv, label='Actual PM2.5', color='black')
    plt.plot(range(len(y_test_inv)), lstm_pred_inv, label='LSTM', linestyle='dashed', color='blue')
    plt.plot(range(len(y_test_inv)), bilstm_pred_inv, label='BiLSTM', linestyle='dashed', color='red')
    plt.plot(range(len(y_test_inv)), convlstm_pred_inv, label='ConvLSTM', linestyle='dashed', color='green')
    plt.plot(range(len(y_test_inv)), hw_forecast[:len(y_test_inv)], label='Holt-Winters', linestyle='dotted', color='orange')
    plt.plot(range(len(y_test_inv)), arima_forecast[:len(y_test_inv)], label='ARIMA', linestyle='dotted', color='purple')
    plt.legend()
    plt.title('PM2.5 Prediction Comparison')
    plt.xlabel('Days')
    plt.ylabel('PM2.5 (µg/m³)')
    plt.grid(True)
    plt.show()

    # --------------- Display metrics ---------------
    metrics = pd.DataFrame({
        "Model": ["LSTM", "BiLSTM", "ConvLSTM", "Holt-Winters", "ARIMA"],
        "MAE": [lstm_metrics[0], bilstm_metrics[0], convlstm_metrics[0], hw_metrics[0], arima_metrics[0]],
        "MSE": [lstm_metrics[1], bilstm_metrics[1], convlstm_metrics[1], hw_metrics[1], arima_metrics[1]],
        "RMSE": [lstm_metrics[2], bilstm_metrics[2], convlstm_metrics[2], hw_metrics[2], arima_metrics[2]],
        "R2 Score": [lstm_metrics[3], bilstm_metrics[3], convlstm_metrics[3], hw_metrics[3], arima_metrics[3]],
        "MAPE": [lstm_metrics[4], bilstm_metrics[4], convlstm_metrics[4], hw_metrics[4], arima_metrics[4]]
    })

    print("\nModel Performance Metrics:\n", metrics.round(4))

    # --------------- Predict for user-specified date ---------------
    future_date = input("\nEnter a future date (YYYY-MM-DD) to predict PM2.5: ")
    try:
        steps_ahead = (pd.to_datetime(future_date) - df.index[-1]).days
        if steps_ahead <= 0:
            print("⚠️ Please enter a date after the last available date in dataset.")
            return
        hw_future = hw_model.forecast(steps_ahead).iloc[-1]
        arima_future = arima_model.forecast(steps_ahead).iloc[-1]
        print(f"\nPredicted PM2.5 on {future_date}:")
        print(f"➡️ Holt-Winters: {hw_future:.2f}")
        print(f"➡️ ARIMA: {arima_future:.2f}")
    except Exception as e:
        print("Error in date input or forecasting:", e)


# =====================
# MAIN EXECUTION
# =====================
if __name__ == "__main__":
    train_and_predict_models()
