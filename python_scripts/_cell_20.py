import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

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
    
    # XGBoost Model
    xgb_model = xgb.XGBRegressor(n_estimators=500, max_depth=10, learning_rate=0.05, colsample_bytree=0.8, subsample=0.8, random_state=42)
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    xgb_model.fit(X_train_flat, y_train)
    xgb_predictions = xgb_model.predict(X_test_flat)
    
    # LSTM Model
    lstm_model = Sequential([
        LSTM(50, activation='relu', input_shape=(SEQ_LENGTH, 1)),
        Dense(1)
    ])
    lstm_model.compile(optimizer='adam', loss='mse')
    lstm_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=1)
    lstm_predictions = lstm_model.predict(X_test)
    
    # Holt-Winters Model
    hw_model = ExponentialSmoothing(df_city['PM2.5'], trend='add', seasonal='add', seasonal_periods=7).fit()
    hw_predictions = hw_model.fittedvalues[-len(y_test):]
    
    # Hybrid Predictions
    xgb_lstm_hybrid = (xgb_predictions + lstm_predictions.flatten()) / 2
    xgb_hw_hybrid = (xgb_predictions + hw_predictions.values) / 2
    
    # Compute error metrics
    models = {
        "XGBoost + LSTM": xgb_lstm_hybrid,
        "XGBoost + Holt-Winters": xgb_hw_hybrid
    }
    
    metrics = []
    for model_name, predictions in models.items():
        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)
        mape = mean_absolute_percentage_error(y_test, predictions)
        metrics.append([model_name, mae, mse, rmse, r2, mape])
    
    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(range(len(y_test)), scaler.inverse_transform(y_test.reshape(-1, 1)), label='Actual PM2.5', color='black')
    plt.plot(range(len(y_test)), scaler.inverse_transform(xgb_lstm_hybrid.reshape(-1, 1)), label='XGBoost + LSTM', linestyle='dashed', color='blue')
    plt.plot(range(len(y_test)), scaler.inverse_transform(xgb_hw_hybrid.reshape(-1, 1)), label='XGBoost + Holt-Winters', linestyle='dashed', color='red')
    plt.legend()
    plt.title(f'XGBoost + LSTM vs XGBoost + Holt-Winters PM2.5 Predictions for {city}')
    plt.xlabel('Days')
    plt.ylabel('PM2.5')
    plt.grid()
    plt.show()
    
    # Display the evaluation metrics
    metrics_df = pd.DataFrame(metrics, columns=["Model", "MAE", "MSE", "RMSE", "R2 Score", "MAPE"])
    print(metrics_df)

# Example usage
if __name__ == "__main__":
    city = input("Enter city name: ")
    train_and_predict_models(city)
