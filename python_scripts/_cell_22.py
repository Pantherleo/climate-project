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
from prophet import Prophet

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
    df_city['PM2.5'] = scaler.fit_transform(df_city[['PM2.5']])
    
    # Train-Test Split
    train_size = int(len(df_city) * 0.8)
    train, test = df_city.iloc[:train_size], df_city.iloc[train_size:]
    
    # Prophet Model
    df_prophet = df_city.reset_index().rename(columns={'date': 'ds', 'PM2.5': 'y'})
    prophet_model = Prophet()
    prophet_model.fit(df_prophet.iloc[:train_size])
    future = prophet_model.make_future_dataframe(periods=len(test))
    prophet_forecast = prophet_model.predict(future)['yhat'].iloc[-len(test):].values
    
    # Holt-Winters Model
    hw_model = ExponentialSmoothing(train['PM2.5'], trend='add', seasonal='add', seasonal_periods=7).fit()
    hw_predictions = hw_model.forecast(len(test))
    
    # Inverse transform predictions
    actual_pm25 = scaler.inverse_transform(test[['PM2.5']])
    prophet_forecast = scaler.inverse_transform(prophet_forecast.reshape(-1, 1))
    hw_predictions = scaler.inverse_transform(hw_predictions.values.reshape(-1, 1))
    
    # Compute error metrics for individual models
    prophet_mae = mean_absolute_error(actual_pm25, prophet_forecast)
    prophet_mse = mean_squared_error(actual_pm25, prophet_forecast)
    prophet_rmse = np.sqrt(prophet_mse)
    prophet_r2 = r2_score(actual_pm25, prophet_forecast)
    prophet_mape = mean_absolute_percentage_error(actual_pm25, prophet_forecast)
    
    hw_mae = mean_absolute_error(actual_pm25, hw_predictions)
    hw_mse = mean_squared_error(actual_pm25, hw_predictions)
    hw_rmse = np.sqrt(hw_mse)
    hw_r2 = r2_score(actual_pm25, hw_predictions)
    hw_mape = mean_absolute_percentage_error(actual_pm25, hw_predictions)
    
    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(range(len(actual_pm25)), actual_pm25, label='Actual PM2.5', color='black')
    plt.plot(range(len(actual_pm25)), prophet_forecast, label='Prophet Predictions', linestyle='dashed', color='blue')
    plt.plot(range(len(actual_pm25)), hw_predictions, label='Holt-Winters Predictions', linestyle='dashed', color='red')
    plt.legend()
    plt.title(f'Prophet vs Holt-Winters PM2.5 Predictions for {city}')
    plt.xlabel('Days')
    plt.ylabel('PM2.5')
    plt.grid()
    plt.show()
    
    # Display the evaluation metrics
    metrics_df = pd.DataFrame({
        "Model": ["Prophet", "Holt-Winters"],
        "MAE": [prophet_mae, hw_mae],
        "MSE": [prophet_mse, hw_mse],
        "RMSE": [prophet_rmse, hw_rmse],
        "R2 Score": [prophet_r2, hw_r2],
        "MAPE": [prophet_mape, hw_mape]
    })
    print(metrics_df)

# Example usage
if __name__ == "__main__":
    city = input("Enter city name: ")
    train_and_predict_models(city)