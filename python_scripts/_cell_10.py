import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv(r'C:\Users\ASUS\Desktop\New folder (2)\delhi_aqi.csv')

# Ensure date column is datetime and sorted
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

# Handle missing values
df['pm2_5'] = df['pm2_5'].interpolate(method='linear')

# Set date as index
df.set_index('date', inplace=True)

# -----------------------------
# Split dataset into train-test (optional for evaluation)
# -----------------------------
train_size = int(len(df) * 0.8)
train, test = df.iloc[:train_size], df.iloc[train_size:]

# -----------------------------
# Train Holt-Winters Model
# -----------------------------
hw_model = ExponentialSmoothing(train['pm2_5'], trend='add', seasonal='add', seasonal_periods=7).fit()
hw_forecast = hw_model.forecast(len(test))

# -----------------------------
# Train ARIMA Model
# -----------------------------
arima_model = ARIMA(train['pm2_5'], order=(5, 1, 0)).fit()
arima_forecast = arima_model.forecast(len(test))

# -----------------------------
# Evaluation Function
# -----------------------------
def calculate_metrics(true, predicted, model_name):
    mse = mean_squared_error(true, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(true, predicted)
    r2 = r2_score(true, predicted)
    mape = np.mean(np.abs((true - predicted) / true)) * 100
    
    print(f"\n📊 {model_name} Performance Metrics:")
    print(f"  MSE  : {mse:.3f}")
    print(f"  RMSE : {rmse:.3f}")
    print(f"  MAE  : {mae:.3f}")
    print(f"  R²   : {r2:.3f}")
    print(f"  MAPE : {mape:.3f}%")

# Show metrics
calculate_metrics(test['pm2_5'], hw_forecast, "Holt-Winters")
calculate_metrics(test['pm2_5'], arima_forecast, "ARIMA")

# -----------------------------
# Predict future date
# -----------------------------
future_date = input("\nEnter a future date (YYYY-MM-DD): ")
future_date = pd.to_datetime(future_date)

# Number of days to forecast
days_ahead = (future_date - df.index[-1]).days

if days_ahead <= 0:
    print("⚠️ Please enter a date after the last available date in the dataset!")
else:
    # Retrain models on full data for best prediction
    hw_full_model = ExponentialSmoothing(df['pm2_5'], trend='add', seasonal='add', seasonal_periods=7).fit()
    arima_full_model = ARIMA(df['pm2_5'], order=(5, 1, 0)).fit()
    
    hw_future_forecast = hw_full_model.forecast(days_ahead)
    arima_future_forecast = arima_full_model.forecast(days_ahead)
    
    # Get last predicted value
    hw_pred_value = hw_future_forecast.iloc[-1]
    arima_pred_value = arima_future_forecast.iloc[-1]
    
    # Display result
    print(f"\n🔮 Forecast for {future_date.strftime('%Y-%m-%d')}:")
    print(f"  Holt-Winters Predicted PM2.5: {hw_pred_value:.2f}")
    print(f"  ARIMA Predicted PM2.5       : {arima_pred_value:.2f}")
    
    # Plot forecasts
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['pm2_5'], label='Actual PM2.5', color='black')
    plt.plot(hw_future_forecast.index, hw_future_forecast, label='Holt-Winters Forecast', linestyle='dashed', color='blue')
    plt.plot(arima_future_forecast.index, arima_future_forecast, label='ARIMA Forecast', linestyle='dashed', color='red')
    plt.axvline(future_date, color='gray', linestyle='--', label='Prediction Date')
    plt.title(f"PM2.5 Forecast up to {future_date.strftime('%Y-%m-%d')}")
    plt.xlabel("Date")
    plt.ylabel("PM2.5 Concentration (µg/m³)")
    plt.legend()
    plt.grid(True)
    plt.show()
