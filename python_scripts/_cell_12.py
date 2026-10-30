import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Conv1D, Flatten, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA

# Load dataset
df['Datetime'] = pd.to_datetime(df['Datetime'])
df['date'] = pd.to_datetime(df['Datetime'].dt.date)

def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data[i:i+seq_length]
        y = data[i+seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

def train_and_predict_models(city):
    df_city = df[df['City'] == city].copy()
    df_city = df_city.groupby('date')[['PM2.5']].mean().reset_index()
    df_city.set_index('date', inplace=True)
    
    # Scaling
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df_city[['PM2.5']])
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
    
    # Compute error metrics
    lstm_mae = mean_absolute_error(y_test, lstm_predictions)
    lstm_mse = mean_squared_error(y_test, lstm_predictions)
    lstm_rmse = np.sqrt(lstm_mse)
    lstm_r2 = r2_score(y_test, lstm_predictions)
    lstm_mape = mean_absolute_percentage_error(y_test, lstm_predictions)
    
    bilstm_mae = mean_absolute_error(y_test, bilstm_predictions)
    bilstm_mse = mean_squared_error(y_test, bilstm_predictions)
    bilstm_rmse = np.sqrt(bilstm_mse)
    bilstm_r2 = r2_score(y_test, bilstm_predictions)
    bilstm_mape = mean_absolute_percentage_error(y_test, bilstm_predictions)
    
    convlstm_mae = mean_absolute_error(y_test, convlstm_predictions)
    convlstm_mse = mean_squared_error(y_test, convlstm_predictions)
    convlstm_rmse = np.sqrt(convlstm_mse)
    convlstm_r2 = r2_score(y_test, convlstm_predictions)
    convlstm_mape = mean_absolute_percentage_error(y_test, convlstm_predictions)
    
    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(range(len(y_test)), scaler.inverse_transform(y_test.reshape(-1, 1)), label='Actual PM2.5', color='black')
    plt.plot(range(len(y_test)), scaler.inverse_transform(lstm_predictions), label='LSTM Predictions', linestyle='dashed', color='blue')
    plt.plot(range(len(y_test)), scaler.inverse_transform(bilstm_predictions), label='BiLSTM Predictions', linestyle='dashed', color='red')
    plt.plot(range(len(y_test)), scaler.inverse_transform(convlstm_predictions), label='ConvLSTM Predictions', linestyle='dashed', color='green')
    plt.legend()
    plt.title(f'LSTM vs BiLSTM vs ConvLSTM PM2.5 Predictions for {city}')
    plt.xlabel('Days')
    plt.ylabel('PM2.5')
    plt.grid()
    plt.show()
    
    # Display the evaluation metrics
    metrics = pd.DataFrame({
        "Model": ["LSTM", "BiLSTM", "ConvLSTM"],
        "MAE": [lstm_mae, bilstm_mae, convlstm_mae],
        "MSE": [lstm_mse, bilstm_mse, convlstm_mse],
        "RMSE": [lstm_rmse, bilstm_rmse, convlstm_rmse],
        "R2 Score": [lstm_r2, bilstm_r2, convlstm_r2],
        "MAPE": [lstm_mape, bilstm_mape, convlstm_mape]
    })
    print(metrics)

# Example usage
if __name__ == "__main__":
    city = input("Enter city name: ")
    train_and_predict_models(city)
