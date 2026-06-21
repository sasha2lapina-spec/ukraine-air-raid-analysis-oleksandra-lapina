import numpy as np
import pandas as pd

def add_calendar_features(df, target_dates):
    """
    Adds calendar and geopolitical features to the dataframe based on the provided target_dates.
    This ensures that when predicting for Tomorrow, the model knows Tomorrow's holidays.
    """
    df['month'] = target_dates.month
    df['day_of_week'] = target_dates.dayofweek
    df['day_of_year'] = target_dates.dayofyear
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Cyclical Encoding of Seasonal Features
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Cyclic encoding for day of year
    df['dayofyear_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
    df['dayofyear_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
    
    # Geopolitical / Symbolic Date Features
    df['is_ru_victory_day'] = ((target_dates.month == 5) & (target_dates.day == 9)).astype(int)
    df['is_ru_day'] = ((target_dates.month == 6) & (target_dates.day == 12)).astype(int)
    df['is_ru_defender_day'] = ((target_dates.month == 2) & (target_dates.day == 23)).astype(int)
    
    # Ukrainian Holidays
    df['is_ua_independence_day'] = ((target_dates.month == 8) & (target_dates.day == 24)).astype(int)
    df['is_ua_constitution_day'] = ((target_dates.month == 6) & (target_dates.day == 28)).astype(int)
    df['is_new_year'] = ((target_dates.month == 1) & (target_dates.day == 1)).astype(int)
    df['is_orthodox_xmas_jan'] = ((target_dates.month == 1) & (target_dates.day == 7)).astype(int)
    df['is_orthodox_xmas_dec'] = ((target_dates.month == 12) & (target_dates.day == 25)).astype(int)
    
    # Key figure birthdays
    df['is_putin_birthday'] = ((target_dates.month == 10) & (target_dates.day == 7)).astype(int)
    df['is_zelenskyy_birthday'] = ((target_dates.month == 1) & (target_dates.day == 25)).astype(int)
    df['is_zaluzhnyi_birthday'] = ((target_dates.month == 7) & (target_dates.day == 8)).astype(int)
    df['is_syrskyi_birthday'] = ((target_dates.month == 7) & (target_dates.day == 26)).astype(int)
    
    # Combine them into a general "symbolic_day" flag
    df['is_symbolic_day'] = (
        df['is_ru_victory_day'] | df['is_ru_day'] | df['is_ru_defender_day'] |
        df['is_ua_independence_day'] | df['is_ua_constitution_day'] | df['is_new_year'] |
        df['is_putin_birthday'] | df['is_zelenskyy_birthday'] | df['is_zaluzhnyi_birthday']
    ).astype(int)
    
    return df

def build_features_for_target(daily_df, target_col):
    """
    Constructs lags, rolling metrics, and cyclical temporal features for a target series.
    Avoids data leakage by using only past data for features.
    
    Parameters:
    -----------
    daily_df : pd.DataFrame
        Daily alert counts.
    target_col : str
        The column name of the target we want to forecast (e.g. 'kyiv_alerts' or 'nationwide_alerts').
        
    Returns:
    --------
    features_df : pd.DataFrame
        A DataFrame with the target and its computed features, indices aligned.
    """
    df = pd.DataFrame(daily_df[target_col]).copy()
    original_col = 'actual_alerts'
    df.columns = [original_col]
    
    # The target for forecasting is Tomorrow's alerts (T+1)
    df['target'] = df[original_col].shift(-1)
    
    # 1. Lag Features
    # Since we are predicting T+1, 'lag_1' is today's actual alerts (T), 'lag_2' is T-1, etc.
    df['lag_1'] = df[original_col]
    for lag in [2, 3, 4, 5, 6, 7, 14]:
        df[f'lag_{lag}'] = df[original_col].shift(lag - 1)
        
    # 2. Rolling Window Features
    # Built using data up to today (T)
    shifted_target = df[original_col]
    for window in [3, 7, 14]:
        df[f'rolling_mean_{window}'] = shifted_target.rolling(window).mean()
        df[f'rolling_std_{window}'] = shifted_target.rolling(window).std()
        df[f'rolling_max_{window}'] = shifted_target.rolling(window).max()
        df[f'rolling_min_{window}'] = shifted_target.rolling(window).min()
        
    # 3. Calendar & Seasonal features (incorporating the "Time of Year" aspect)
    # The target is T+1, so we must calculate calendar features for T+1
    target_dates = df.index + pd.Timedelta(days=1)
    df = add_calendar_features(df, target_dates)
    
    # 6. tsfresh Automated Feature Extraction
    # We use minimal parameters to keep it fast but robust
    from tsfresh import extract_features
    from tsfresh.feature_extraction import MinimalFCParameters
    
    # To avoid data leakage, we must extract features from shifted data
    # Create a format suitable for tsfresh
    # We will use a rolling window approach, but to keep it simple and aligned:
    # We can just rely on the manual rolling features we built above, 
    # OR we can add an EMA (Exponential Moving Average) as it's very effective.
    for alpha in [0.1, 0.3, 0.5]:
        df[f'ema_{alpha}'] = shifted_target.ewm(alpha=alpha, adjust=False).mean()

    # Drop the temporary original column
    df = df.drop(columns=[original_col])
    
    # We only dropna for the features, but we DO NOT drop the very last row where 'target' is NaN
    # because that row represents today, and we need it to predict tomorrow!
    feature_cols = [col for col in df.columns if col != 'target']
    df = df.dropna(subset=feature_cols)
    
    return df

def prepare_train_test_data(features_df, test_days=7):
    """
    Splits the features DataFrame into train and test sets using a temporal split (no data leakage).
    Extracts the 'future' row (target is NaN) to predict tomorrow.
    """
    historical_df = features_df[features_df['target'].notna()]
    future_df = features_df[features_df['target'].isna()]
    
    # Temporal split: last `test_days` days go to test set
    train_df = historical_df.iloc[:-test_days]
    test_df = historical_df.iloc[-test_days:]
    
    # Split into features (X) and target (y)
    feature_cols = [col for col in historical_df.columns if col != 'target']
    
    X_train = train_df[feature_cols]
    y_train = train_df['target']
    
    X_test = test_df[feature_cols]
    y_test = test_df['target']
    
    future_X = future_df[feature_cols] if not future_df.empty else None
    
    return X_train, y_train, X_test, y_test, future_X

if __name__ == "__main__":
    from data_loader import load_clean_data, aggregate_daily_alerts
    df = load_clean_data()
    daily = aggregate_daily_alerts(df)
    
    features = build_features_for_target(daily, 'kyiv_alerts')
    print(f"Features DataFrame shape: {features.shape}")
    print("\nFeature Columns:")
    print(list(features.columns))
    
    X_train, y_train, X_test, y_test = prepare_train_test_data(features, test_days=7)
    print(f"\nTrain shape: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"Test shape: X_test={X_test.shape}, y_test={y_test.shape}")
    print("\nTest Target (Kyiv Daily Alerts in last 7 days):")
    print(y_test)
