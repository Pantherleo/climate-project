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
    data_scaled = scaler.fit_transform(df_city[['PM2.5']])
    SEQ_LENGTH = 14
    X, y = create_sequences(data_scaled, SEQ_LENGTH)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Prophet Model
    df_prophet = df_city.reset_index().rename(columns={'date': 'ds', 'PM2.5': 'y'})
    prophet_model = Prophet()
    prophet_model.fit(df_prophet[:-len(y_test)])
    future = prophet_model.make_future_dataframe(periods=len(y_test))
    prophet_forecast = prophet_model.predict(future)[-len(y_test):]['yhat'].values
    
    # Holt-Winters Model
    hw_model = ExponentialSmoothing(df_city['PM2.5'], trend='add', seasonal='add', seasonal_periods=7).fit()
    hw_predictions = hw_model.fittedvalues[-len(y_test):]
    
    # Compute error metrics for individual models
    prophet_mae = mean_absolute_error(y_test, prophet_forecast)
    prophet_mse = mean_squared_error(y_test, prophet_forecast)
    prophet_rmse = np.sqrt(prophet_mse)
    prophet_r2 = r2_score(y_test, prophet_forecast)
    prophet_mape = mean_absolute_percentage_error(y_test, prophet_forecast)
    
    hw_mae = mean_absolute_error(y_test, hw_predictions)
    hw_mse = mean_squared_error(y_test, hw_predictions)
    hw_rmse = np.sqrt(hw_mse)
    hw_r2 = r2_score(y_test, hw_predictions)
    hw_mape = mean_absolute_percentage_error(y_test, hw_predictions)
    
    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(range(len(y_test)), scaler.inverse_transform(y_test.reshape(-1, 1)), label='Actual PM2.5', color='black')
    plt.plot(range(len(y_test)), scaler.inverse_transform(prophet_forecast.reshape(-1, 1)), label='Prophet Predictions', linestyle='dashed', color='blue')
    plt.plot(range(len(y_test)), scaler.inverse_transform(hw_predictions.values.reshape(-1, 1)), label='Holt-Winters Predictions', linestyle='dashed', color='red')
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
