from tensorflow.keras.layers import ConvLSTM2D, Flatten

def train_and_predict_hybrid_convlstm(future_date):
    df_city = df.groupby('date')[['pm2_5']].mean().reset_index()
    df_city = create_features(df_city)

    X = df_city.drop(columns=['date', 'pm2_5'])
    y = df_city['pm2_5']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))

    # XGBoost
    xgb_model = xgb.XGBRegressor(
        n_estimators=500, max_depth=10, learning_rate=0.05,
        colsample_bytree=0.8, subsample=0.8, random_state=42
    )
    xgb_model.fit(X_train_scaled, y_train)

    # ConvLSTM
    SEQ_LENGTH = 60
    X_lstm, y_lstm = create_lstm_sequences(X_train_scaled, SEQ_LENGTH)
    X_lstm_test, y_lstm_test = create_lstm_sequences(X_test_scaled, SEQ_LENGTH)

    # Reshape for ConvLSTM: (samples, timesteps, rows, cols, channels)
    X_lstm = X_lstm.reshape((X_lstm.shape[0], SEQ_LENGTH, 1, 1, X_lstm.shape[2]))
    X_lstm_test = X_lstm_test.reshape((X_lstm_test.shape[0], SEQ_LENGTH, 1, 1, X_lstm_test.shape[2]))

    model = Sequential([
        ConvLSTM2D(filters=64, kernel_size=(1, 1), activation='relu', input_shape=(SEQ_LENGTH, 1, 1, X_lstm.shape[-1])),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_lstm, y_lstm, epochs=25, batch_size=8, verbose=1)

    # Predictions
    xgb_preds = xgb_model.predict(X_test_scaled)
    lstm_preds_scaled = model.predict(X_lstm_test)
    lstm_preds = scaler_y.inverse_transform(lstm_preds_scaled)
    y_test_inv = y_test.values[-len(lstm_preds):]

    hybrid_preds = (xgb_preds[-len(lstm_preds):] + lstm_preds.flatten()) / 2

    # Metrics
    def metrics(y_true, y_pred):
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true, y_pred)
        return mse, mae, rmse, r2, mape

    mse_h, mae_h, rmse_h, r2_h, mape_h = metrics(y_test_inv, hybrid_preds)

    print("\n📊 Hybrid ConvLSTM + XGBoost Results:")
    print(f"MSE  : {mse_h:.4f}")
    print(f"MAE  : {mae_h:.4f}")
    print(f"RMSE : {rmse_h:.4f}")
    print(f"R²   : {r2_h:.4f}")
    print(f"MAPE : {mape_h*100:.2f}%")

    # Visualization
    plt.figure(figsize=(12, 6))
    plt.plot(y_test.values, label='Actual', color='black')
    plt.plot(hybrid_preds, label='Hybrid (ConvLSTM + XGB)', linestyle='dashed', color='purple')
    plt.legend()
    plt.title('PM2.5 Predictions vs Actual (Hybrid ConvLSTM + XGBoost)')
    plt.show()

# Example run
train_and_predict_hybrid_convlstm('2025-10-20')
