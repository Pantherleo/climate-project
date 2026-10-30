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
def load_data(file_path):
    df = pd.read_csv(file_path, parse_dates=['Datetime'])
    df['date'] = pd.to_datetime(df['Datetime'].dt.date)
    return df

def train_and_predict_models(city, df):
    df_city = df[df['City'].str.lower() == city.lower()].copy()
    df_city = df_city.groupby('date')[['PM2.5']].mean().reset_index()
    df_city.set_index('date', inplace=True)
    
    # Train-Test Split
    train_size = int(len(df_city) * 0.8)
    train, test = df_city.iloc[:train_size], df_city.iloc[train_size:]
    
    # Prophet Model
    df_prophet = df_city.reset_index().rename(columns={'date': 'ds', 'PM2.5': 'y'})
    prophet_model = Prophet()
    prophet_model.fit(df_prophet.iloc[:train_size])
    future = prophet_model.make_future_dataframe(periods=len(test), freq='D')
    prophet_forecast = prophet_model.predict(future)['yhat'].iloc[-len(test):].values
    
    # Holt-Winters Model
    hw_model = ExponentialSmoothing(train['PM2.5'], trend='add', seasonal='add', seasonal_periods=7).fit()
    hw_predictions = hw_model.forecast(len(test)).values
    
    # Compute error metrics for individual models
    prophet_mae = mean_absolute_error(test['PM2.5'], prophet_forecast)
    prophet_mse = mean_squared_error(test['PM2.5'], prophet_forecast)
    prophet_rmse = np.sqrt(prophet_mse)
    prophet_r2 = r2_score(test['PM2.5'], prophet_forecast)
    prophet_mape = mean_absolute_percentage_error(test['PM2.5'], prophet_forecast)
    
    hw_mae = mean_absolute_error(test['PM2.5'], hw_predictions)
    hw_mse = mean_squared_error(test['PM2.5'], hw_predictions)
    hw_rmse = np.sqrt(hw_mse)
    hw_r2 = r2_score(test['PM2.5'], hw_predictions)
    hw_mape = mean_absolute_percentage_error(test['PM2.5'], hw_predictions)
    
    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(test.index, test['PM2.5'], label='Actual PM2.5', color='black', linewidth=2)
    plt.plot(test.index, prophet_forecast, label='Prophet Predictions', linestyle='dashed', color='blue', linewidth=2)
    plt.plot(test.index, hw_predictions, label='Holt-Winters Predictions', linestyle='dashed', color='red', linewidth=2)
    plt.legend()
    plt.title(f'Prophet vs Holt-Winters PM2.5 Predictions for {city}')
    plt.xlabel('Date')
    plt.ylabel('PM2.5')
    plt.grid(True, linestyle='--', alpha=0.6)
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
    file_path = r'C:\Users\ASUS\Desktop\Climate1\sorted_aqi_hourly_dataset.csv'
    df = load_data(file_path)
    city = input("Enter city name: ")
    train_and_predict_models(city, df)
