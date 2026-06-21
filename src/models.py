import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import os

def compute_mape(y_true, y_pred):
    """Computes Mean Absolute Percentage Error, omitting zero actual values."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask = y_true != 0
    if not mask.any():
        return 0.0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def evaluate_predictions(y_true, y_pred, model_name):
    """Calculates forecasting evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = compute_mape(y_true, y_pred)
    
    print(f"[{model_name}] MAE: {mae:.4f} | RMSE: {rmse:.4f} | MAPE: {mape:.2f}%")
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}

def run_seasonal_naive(train_series, test_series):
    """
    Seasonal Naive baseline: predicts daily count based on the count exactly 7 days ago.
    """
    # Align indices: for each date in test_series, find the value from 7 days ago
    predictions = []
    full_series = pd.concat([train_series, test_series])
    
    for date in test_series.index:
        target_date = date - pd.Timedelta(days=7)
        if target_date in full_series.index:
            predictions.append(full_series.loc[target_date])
        else:
            # Fallback if historical data not present
            predictions.append(train_series.mean())
            
    pred_series = pd.Series(predictions, index=test_series.index)
    return pred_series

def run_sarimax(train_series, test_series):
    """
    Fits a seasonal SARIMAX model on training data and forecasts out-of-sample.
    Uses order=(1,1,1) and seasonal_order=(1,0,1,7).
    """
    # Fit SARIMAX
    # Simple order and seasonal order (7-day cycle)
    model = SARIMAX(
        train_series,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    model_fit = model.fit(disp=False)
    
    # Forecast the next length of test_series
    forecast = model_fit.forecast(steps=len(test_series))
    
    # Ensure no negative predictions (alert counts cannot be negative)
    forecast = np.clip(forecast, 0, None)
    
    return pd.Series(forecast, index=test_series.index)

def run_xgboost(X_train, y_train, X_test, y_test):
    """
    Trains an XGBoost Regressor on features and predicts on the test set.
    """
    model = XGBRegressor(
        objective='count:poisson',
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Predict on test set
    predictions = model.predict(X_test)
    
    # Round Poisson predictions to nearest integer
    predictions = np.round(predictions)
    
    return pd.Series(predictions, index=y_test.index), model

def plot_forecast_comparison(y_test, predictions_dict, target_name="Kyiv"):
    """Plots and saves the comparison between actual values and forecasts from various models."""
    plt.figure(figsize=(12, 6), dpi=300)
    
    plt.plot(y_test.index, y_test.values, 'o-', color='black', linewidth=2, label='Actual Alerts')
    
    colors = {
        'Seasonal Naive Baseline': 'gray',
        'SARIMAX': 'blue',
        'XGBoost': 'orange'
    }
    
    styles = {
        'Seasonal Naive Baseline': '--',
        'SARIMAX': '-',
        'XGBoost': '-'
    }
    
    for model_name, preds in predictions_dict.items():
        plt.plot(
            preds.index, 
            preds.values, 
            linestyle=styles.get(model_name, '-'), 
            color=colors.get(model_name, 'blue'),
            marker='o',
            alpha=0.8,
            label=model_name
        )
        
    plt.title(f'7-Day Air Raid Alerts Forecast Comparison for {target_name}', fontsize=15, fontweight='bold', pad=15)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Number of Daily Alerts', fontsize=12)
    plt.legend(frameon=True, facecolor='white')
    plt.xticks(y_test.index, y_test.index.strftime('%Y-%m-%d'), rotation=15)
    plt.tight_layout()
    
    plots_dir = "plots"
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
        
    plot_path = os.path.join(plots_dir, f'forecast_comparison_{target_name.lower()}.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"Saved forecast comparison plot to: {plot_path}")

def run_forecasting_pipeline(daily_df, target_col='kyiv_alerts', target_name='Kyiv', test_days=7):
    """Orchestrates feature extraction, modeling, evaluation, and plotting."""
    from features import build_features_for_target
    from sklearn.model_selection import TimeSeriesSplit
    from track_correlations import export_feature_correlations
    
    print(f"\n--- Forecasting Pipeline for {target_name} ---")
    
    # 1. Build features
    features_df = build_features_for_target(daily_df, target_col)
    
    # Separate historical data for validation from future data for prediction
    historical_df = features_df[features_df['target'].notna()]
    future_df = features_df[features_df['target'].isna()]
    
    # Validate Hypotheses & Export Correlations (using historical only)
    export_feature_correlations(historical_df, target_col='target', output_dir='data')
    
    feature_cols = [col for col in historical_df.columns if col != 'target']
    X = historical_df[feature_cols]
    y = historical_df['target']
    future_X = future_df[feature_cols]
    
    # Walk-Forward Validation
    n_splits = 3
    tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_days)
    
    print(f"\nStarting Walk-Forward Validation ({n_splits} folds)...")
    
    naive_metrics_list, sarimax_metrics_list, xgb_metrics_list = [], [], []
    
    fold = 1
    for train_index, test_index in tscv.split(X):
        print(f"\n--- Fold {fold} ---")
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        
        train_series, test_series = y_train, y_test
        
        # 2. Run Models
        naive_preds = run_seasonal_naive(train_series, test_series)
        sarimax_preds = run_sarimax(train_series, test_series)
        xgb_preds, xgb_model = run_xgboost(X_train, y_train, X_test, y_test)
        
        # 3. Evaluate
        print("Evaluating Fold:")
        naive_metrics = evaluate_predictions(y_test, naive_preds, "Seasonal Naive Baseline")
        sarimax_metrics = evaluate_predictions(y_test, sarimax_preds, "SARIMAX")
        xgb_metrics = evaluate_predictions(y_test, xgb_preds, "XGBoost")
        
        naive_metrics_list.append(naive_metrics)
        sarimax_metrics_list.append(sarimax_metrics)
        xgb_metrics_list.append(xgb_metrics)
        fold += 1
        
    print("\n--- Walk-Forward Validation Average Results ---")
    def print_avg_metrics(metrics_list, name):
        avg_mae = np.mean([m['MAE'] for m in metrics_list])
        avg_rmse = np.mean([m['RMSE'] for m in metrics_list])
        avg_mape = np.mean([m['MAPE'] for m in metrics_list])
        print(f"[{name}] Avg MAE: {avg_mae:.4f} | Avg RMSE: {avg_rmse:.4f} | Avg MAPE: {avg_mape:.2f}%")
        return {"MAE": avg_mae, "RMSE": avg_rmse, "MAPE": avg_mape}
        
    avg_naive = print_avg_metrics(naive_metrics_list, "Seasonal Naive Baseline")
    avg_sarimax = print_avg_metrics(sarimax_metrics_list, "SARIMAX")
    avg_xgb = print_avg_metrics(xgb_metrics_list, "XGBoost")
    
    # 4. Plot Comparison (Using the last fold for visualization)
    predictions_dict = {
        'Seasonal Naive Baseline': naive_preds,
        'SARIMAX': sarimax_preds,
        'XGBoost': xgb_preds
    }
    plot_forecast_comparison(y_test, predictions_dict, target_name)
    
    import xgboost as xgb
    final_model_xgb = xgb.XGBRegressor(objective='count:poisson', n_estimators=100, learning_rate=0.05, max_depth=4)
    final_model_xgb.fit(X, y)
    
    future_predictions = []
    future_dates = []
    tomorrow_intel = 0
    
    if not future_X.empty:
        import datetime
        from external_data import get_weather_forecast
        
        current_x = future_X.copy()
        today_date = current_x.index[0]
        
        # Fetch actual forecast instead of freezing weather
        forecast_weather_df = get_weather_forecast(days=10)
        
        if 'telegram_threat_flag' in current_x.columns:
            tomorrow_intel = current_x['telegram_threat_flag'].iloc[0]
            
        history = list(historical_df['target'].dropna().values)
        
        for i in range(7):
            pred = final_model_xgb.predict(current_x)[0]
            pred = int(np.round(pred))
            future_predictions.append(pred)
            
            next_date = today_date + datetime.timedelta(days=i+1)
            future_dates.append(next_date)
            
            history.append(pred)
            
            next_x = current_x.copy()
            next_x.index = [next_date] # Fix index tracking
            
            # Update Weather with true forecast
            if not forecast_weather_df.empty and next_date in forecast_weather_df.index:
                if 'temperature_2m_mean' in next_x.columns:
                    next_x['temperature_2m_mean'] = forecast_weather_df.loc[next_date, 'temperature_2m_mean']
                if 'precipitation_sum' in next_x.columns:
                    next_x['precipitation_sum'] = forecast_weather_df.loc[next_date, 'precipitation_sum']
                if 'cloudcover_mean' in next_x.columns:
                    next_x['cloudcover_mean'] = forecast_weather_df.loc[next_date, 'cloudcover_mean']
            
            # Update Lags
            next_x['lag_1'] = history[-1]
            for lag in [2, 3, 4, 5, 6, 7, 14]:
                if len(history) >= lag:
                    next_x[f'lag_{lag}'] = history[-lag]
                    
            # Update Rolling Means
            for window in [3, 7, 14]:
                if len(history) >= window:
                    window_slice = history[-window:]
                    next_x[f'rolling_mean_{window}'] = np.mean(window_slice)
                    next_x[f'rolling_std_{window}'] = np.std(window_slice)
                    next_x[f'rolling_max_{window}'] = np.max(window_slice)
                    next_x[f'rolling_min_{window}'] = np.min(window_slice)
                    
            # Update EMA
            for alpha in [0.1, 0.3, 0.5]:
                prev_ema = current_x[f'ema_{alpha}'].iloc[0]
                next_x[f'ema_{alpha}'] = alpha * history[-1] + (1 - alpha) * prev_ema
                
            # Update Calendar and Geopolitical flags for the target prediction date
            from features import add_calendar_features
            pred_target_dates = next_x.index + datetime.timedelta(days=1)
            next_x = add_calendar_features(next_x, pred_target_dates)
            
            # Update Astronomical (Moon)
            from external_data import get_moon_phase
            moon_illum = get_moon_phase(pred_target_dates)['moon_illumination'].iloc[0]
            if 'moon_illumination' in next_x.columns:
                next_x['moon_illumination'] = moon_illum
                
            # Decay Tactical Intelligence (Threats aren't eternal)
            if 'telegram_threat_flag' in next_x.columns:
                next_x['telegram_threat_flag'] = 0.0
            
            current_x = next_x
            
    # Return metrics for comparisons
    return {
        "naive": avg_naive,
        "sarimax": avg_sarimax,
        "xgboost": avg_xgb,
        "actual": y_test,
        "predictions": predictions_dict,
        "xgb_model": final_model_xgb,
        "feature_names": list(X.columns),
        "telegram_threat_flag": historical_df['telegram_threat_flag'].loc[y_test.index] if 'telegram_threat_flag' in historical_df.columns else pd.Series(0, index=y_test.index),
        "future_forecasts": future_predictions,
        "future_dates": future_dates,
        "tomorrow_intel": tomorrow_intel
    }
