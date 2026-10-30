import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
import xgboost as xgb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Conv1D, Flatten, Dense
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from skopt import gp_minimize
from skopt.space import Real
import warnings
warnings.filterwarnings("ignore")

# --------------------- Load Dataset ---------------------
df = pd.read_csv(r'C:\Users\ASUS\Desktop\New folder (2)\delhi_aqi.csv')
df['date'] = pd.to_datetime(df['date'])
df = df[['date','pm2_5']].sort_values('date')

# --------------------- Sequence Creation ---------------------
def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        xs.append(data[i:i+seq_length])
        ys.append(data[i+seq_length])
    return np.array(xs), np.array(ys)

# --------------------- Metrics Function ---------------------
def compute_metrics(y_true, y_pred):
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    return mae, mse, rmse, r2, mape

# --------------------- Ensemble MAPE Function ---------------------
def ensemble_mape(weights, pred1, pred2, y_true):
    w1 = weights[0]
    ensemble_pred = w1*pred1 + (1-w1)*pred2
    return mean_absolute_percentage_error(y_true, ensemble_pred)

# --------------------- Model Training ---------------------
SEQ_LENGTH = 14

# Scaling
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(df[['pm2_5']])
X, y = create_sequences(data_scaled, SEQ_LENGTH)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# --------------------- LSTM ---------------------
lstm_model = Sequential([LSTM(50, activation='relu', input_shape=(SEQ_LENGTH,1)), Dense(1)])
lstm_model.compile(optimizer='adam', loss='mse')
lstm_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0)
lstm_preds = lstm_model.predict(X_test)

# --------------------- BiLSTM ---------------------
bilstm_model = Sequential([
    Bidirectional(LSTM(50, activation='relu', return_sequences=True), input_shape=(SEQ_LENGTH,1)),
    Bidirectional(LSTM(50)),
    Dense(1)
])
bilstm_model.compile(optimizer='adam', loss='mse')
bilstm_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0)
bilstm_preds = bilstm_model.predict(X_test)

# --------------------- ConvLSTM ---------------------
convlstm_model = Sequential([
    Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(SEQ_LENGTH,1)),
    Flatten(),
    Dense(50, activation='relu'),
    Dense(1)
])
convlstm_model.compile(optimizer='adam', loss='mse')
convlstm_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0)
convlstm_preds = convlstm_model.predict(X_test)

# --------------------- XGBoost ---------------------
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)
xgb_model = xgb.XGBRegressor(n_estimators=500, max_depth=10, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8)
xgb_model.fit(X_train_flat, y_train.flatten())
xgb_preds = xgb_model.predict(X_test_flat)

# --------------------- Holt-Winters ---------------------
df_hw = df.set_index('date')
hw_model = ExponentialSmoothing(df_hw['pm2_5'], trend='add', seasonal='add', seasonal_periods=7).fit()
hw_pred_full = hw_model.fittedvalues[-len(y_test):].values

# --------------------- Inverse Scaling ---------------------
y_test_inv = scaler.inverse_transform(y_test.reshape(-1,1)).flatten()
lstm_preds_inv = scaler.inverse_transform(lstm_preds).flatten()
bilstm_preds_inv = scaler.inverse_transform(bilstm_preds).flatten()
convlstm_preds_inv = scaler.inverse_transform(convlstm_preds).flatten()
xgb_preds_inv = scaler.inverse_transform(xgb_preds.reshape(-1,1)).flatten()
hw_preds_inv = hw_pred_full  # original scale

# --------------------- Compute Base Metrics ---------------------
metrics_df = pd.DataFrame({
    "Model":["LSTM","BiLSTM","ConvLSTM","XGBoost","Holt-Winters"],
    "MAE":[*compute_metrics(y_test_inv, lstm_preds_inv)[:1],
           *compute_metrics(y_test_inv, bilstm_preds_inv)[:1],
           *compute_metrics(y_test_inv, convlstm_preds_inv)[:1],
           *compute_metrics(y_test_inv, xgb_preds_inv)[:1],
           *compute_metrics(y_test_inv, hw_preds_inv)[:1]],
    "MSE":[*compute_metrics(y_test_inv, lstm_preds_inv)[1:2],
           *compute_metrics(y_test_inv, bilstm_preds_inv)[1:2],
           *compute_metrics(y_test_inv, convlstm_preds_inv)[1:2],
           *compute_metrics(y_test_inv, xgb_preds_inv)[1:2],
           *compute_metrics(y_test_inv, hw_preds_inv)[1:2]],
    "RMSE":[*compute_metrics(y_test_inv, lstm_preds_inv)[2:3],
           *compute_metrics(y_test_inv, bilstm_preds_inv)[2:3],
           *compute_metrics(y_test_inv, convlstm_preds_inv)[2:3],
           *compute_metrics(y_test_inv, xgb_preds_inv)[2:3],
           *compute_metrics(y_test_inv, hw_preds_inv)[2:3]],
    "R2":[*compute_metrics(y_test_inv, lstm_preds_inv)[3:4],
           *compute_metrics(y_test_inv, bilstm_preds_inv)[3:4],
           *compute_metrics(y_test_inv, convlstm_preds_inv)[3:4],
           *compute_metrics(y_test_inv, xgb_preds_inv)[3:4],
           *compute_metrics(y_test_inv, hw_preds_inv)[3:4]],
    "MAPE":[*compute_metrics(y_test_inv, lstm_preds_inv)[4:5],
            *compute_metrics(y_test_inv, bilstm_preds_inv)[4:5],
            *compute_metrics(y_test_inv, convlstm_preds_inv)[4:5],
            *compute_metrics(y_test_inv, xgb_preds_inv)[4:5],
            *compute_metrics(y_test_inv, hw_preds_inv)[4:5]],
})
print("Base Models Metrics:")
print(metrics_df)

# --------------------- Ensemble Optimization ---------------------
space = [Real(0.0,1.0, name='w1')]

# XGBoost + ConvLSTM
def objective_xgb_convlstm(w_list):
    w1 = w_list[0]
    return ensemble_mape([w1], xgb_preds_inv, convlstm_preds_inv, y_test_inv)

res_xgb_convlstm = gp_minimize(objective_xgb_convlstm, dimensions=space, n_calls=20, random_state=42)
best_w_xgb_convlstm = res_xgb_convlstm.x[0]
ensemble_xgb_convlstm = best_w_xgb_convlstm*xgb_preds_inv + (1-best_w_xgb_convlstm)*convlstm_preds_inv
metrics_xgb_convlstm = compute_metrics(y_test_inv, ensemble_xgb_convlstm)

# Holt-Winters + ConvLSTM
def objective_hw_convlstm(w_list):
    w1 = w_list[0]
    return ensemble_mape([w1], hw_preds_inv, convlstm_preds_inv, y_test_inv)

res_hw_convlstm = gp_minimize(objective_hw_convlstm, dimensions=space, n_calls=20, random_state=42)
best_w_hw_convlstm = res_hw_convlstm.x[0]
ensemble_hw_convlstm = best_w_hw_convlstm*hw_preds_inv + (1-best_w_hw_convlstm)*convlstm_preds_inv
metrics_hw_convlstm = compute_metrics(y_test_inv, ensemble_hw_convlstm)

# Holt-Winters + XGBoost
def objective_hw_xgb(w_list):
    w1 = w_list[0]
    return ensemble_mape([w1], hw_preds_inv, xgb_preds_inv, y_test_inv)

res_hw_xgb = gp_minimize(objective_hw_xgb, dimensions=space, n_calls=20, random_state=42)
best_w_hw_xgb = res_hw_xgb.x[0]
ensemble_hw_xgb = best_w_hw_xgb*hw_preds_inv + (1-best_w_hw_xgb)*xgb_preds_inv
metrics_hw_xgb = compute_metrics(y_test_inv, ensemble_hw_xgb)

# --------------------- Display Ensemble Metrics ---------------------
ensemble_metrics_df = pd.DataFrame({
    "Ensemble":["XGBoost+ConvLSTM","Holt-Winters+ConvLSTM","Holt-Winters+XGBoost"],
    "MAE":[metrics_xgb_convlstm[0], metrics_hw_convlstm[0], metrics_hw_xgb[0]],
    "MSE":[metrics_xgb_convlstm[1], metrics_hw_convlstm[1], metrics_hw_xgb[1]],
    "RMSE":[metrics_xgb_convlstm[2], metrics_hw_convlstm[2], metrics_hw_xgb[2]],
    "R2":[metrics_xgb_convlstm[3], metrics_hw_convlstm[3], metrics_hw_xgb[3]],
    "MAPE":[metrics_xgb_convlstm[4], metrics_hw_convlstm[4], metrics_hw_xgb[4]],
    "Best Weight":[best_w_xgb_convlstm, best_w_hw_convlstm, best_w_hw_xgb]
})
print("\nEnsemble Models Metrics:")
print(ensemble_metrics_df)

# --------------------- Visualization ---------------------
plt.figure(figsize=(12,6))
plt.plot(y_test_inv, label='Actual PM2.5', color='black')
plt.plot(ensemble_xgb_convlstm, label='XGB+ConvLSTM', linestyle='dashed')
plt.plot(ensemble_hw_convlstm, label='HW+ConvLSTM', linestyle='dotted')
plt.plot(ensemble_hw_xgb, label='HW+XGB', linestyle='dashdot')
plt.legend()
plt.title('Ensemble Predictions')
plt.xlabel('Days')
plt.ylabel('PM2.5')
plt.show()
