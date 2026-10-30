import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("/mnt/data/sorted_aqi_hourly_dataset.csv")
df['Datetime'] = pd.to_datetime(df['Datetime'])
df['date'] = df['Datetime'].dt.date

df_daily = df.groupby(['City', 'date'])[['PM2.5', 'PM10']].mean().reset_index()
df_daily['Index Value'] = df_daily['PM2.5']  # Approximate AQI

df_daily['date'] = pd.to_datetime(df_daily['date'])

def train_hybrid_model(city, future_date):
    df_city = df_daily[df_daily['City'] == city].copy()
    if df_city.empty:
        return f"City '{city}' not found in the dataset."

    df_city.set_index('date', inplace=True)
    df_city = df_city.asfreq('D')
    df_city['Index Value'] = df_city['Index Value'].fillna(df_city['Index Value'].rolling(7, min_periods=1).mean())

    # Train Holt-Winters Model
    model_hw = ExponentialSmoothing(
        df_city['Index Value'], 
        trend='mul', 
        seasonal='mul', 
        seasonal_periods=365
    ).fit()

    df_city['HW_Predicted'] = model_hw.fittedvalues
    df_city['Error'] = df_city['Index Value'] - df_city['HW_Predicted']

    # Feature Engineering for XGBoost
    df_city['day'] = df_city.index.day
    df_city['month'] = df_city.index.month
    df_city['year'] = df_city.index.year
    df_city['dayofweek'] = df_city.index.dayofweek

    features = ['day', 'month', 'year', 'dayofweek']
    X = df_city[features]
    y = df_city['Error']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    model_xgb = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1)
    model_xgb.fit(X_train, y_train)
    
    # Evaluate XGBoost model
    y_pred_test = model_xgb.predict(X_test)
    mse = mean_squared_error(y_test, y_pred_test)
    
    # Predict future AQI
    future_date = pd.to_datetime(future_date)
    days_ahead = (future_date - df_city.index[-1]).days
    if days_ahead < 1:
        return "Future date must be beyond the last recorded date."
    
    hw_forecast = model_hw.forecast(steps=days_ahead).iloc[-1]
    
    future_features = pd.DataFrame({
        "day": [future_date.day],
        "month": [future_date.month],
        "year": [future_date.year],
        "dayofweek": [future_date.dayofweek]
    })
    
    xgb_correction = model_xgb.predict(future_features)[0]
    final_prediction = hw_forecast + xgb_correction
    final_prediction = max(final_prediction, 0)

    past_errors = np.abs(df_city['HW_Predicted'] - df_city['Index Value'])
    mape = np.mean((past_errors / df_city['Index Value'].replace(0, np.nan)).dropna())
    confidence_prob = max(0, 1 - mape) * 100

    return {
        "City": city,
        "Future Date": future_date.strftime("%Y-%m-%d"),
        "Predicted AQI": round(final_prediction, 2),
        "Prediction Confidence": round(confidence_prob, 2),
        "MSE": round(mse, 2)
    }

# Example usage
if __name__ == "__main__":
    city_name = input("Enter city name: ")
    future_date = input("Enter future date (YYYY-MM-DD): ")
    result = train_hybrid_model(city_name, future_date)
    print("\nHybrid AQI Prediction Result:")
    print(result)
