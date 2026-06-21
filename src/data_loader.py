import os
import requests
import pandas as pd

DATA_DIR = "data"
CSV_URL = "https://raw.githubusercontent.com/Vadimkin/ukrainian-air-raid-sirens-dataset/main/datasets/volunteer_data_en.csv"
LOCAL_CSV = os.path.join(DATA_DIR, "volunteer_data_en.csv")

def download_data():
    """Downloads the air raid sirens dataset if not cached locally."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created directory: {DATA_DIR}")
        
    if not os.path.exists(LOCAL_CSV):
        print(f"Downloading dataset from {CSV_URL}...")
        response = requests.get(CSV_URL, stream=True)
        if response.status_code == 200:
            with open(LOCAL_CSV, 'wb') as f:
                for chunk in response.iter_content(chunk_size=1024*1024):
                    if chunk:
                        f.write(chunk)
            print("Download completed and saved locally.")
        else:
            raise Exception(f"Failed to download data: HTTP {response.status_code}")
    else:
        print("Using cached local dataset.")

def load_clean_data():
    """Loads and cleans the dataset, handling timezone conversions explicitly."""
    download_data()
    
    print("Loading dataset into memory...")
    # Load only necessary columns to optimize memory
    cols = ['region', 'started_at', 'finished_at']
    df = pd.read_csv(LOCAL_CSV, usecols=cols)
    
    print("Converting timestamps and handling timezones...")
    # Explicit UTC-to-Europe/Kyiv conversion
    # The source data is in UTC, we localize to UTC, and convert to Europe/Kyiv (EET/EEST)
    df['started_at'] = pd.to_datetime(df['started_at'], errors='coerce')
    df['finished_at'] = pd.to_datetime(df['finished_at'], errors='coerce')
    
    # Localize and convert timezone robustly
    if df['started_at'].dt.tz is None:
        df['started_at_local'] = df['started_at'].dt.tz_localize('UTC').dt.tz_convert('Europe/Kyiv')
    else:
        df['started_at_local'] = df['started_at'].dt.tz_convert('Europe/Kyiv')
    
    # If finished_at is missing, fill it with started_at + 30 minutes (per dataset docs)
    mask_missing_end = df['finished_at'].isna()
    df.loc[mask_missing_end, 'finished_at'] = df.loc[mask_missing_end, 'started_at'] + pd.Timedelta(minutes=30)
    
    if df['finished_at'].dt.tz is None:
        df['finished_at_local'] = df['finished_at'].dt.tz_localize('UTC').dt.tz_convert('Europe/Kyiv')
    else:
        df['finished_at_local'] = df['finished_at'].dt.tz_convert('Europe/Kyiv')
    
    # Calculate duration in minutes
    df['duration_min'] = (df['finished_at_local'] - df['started_at_local']).dt.total_seconds() / 60.0
    
    # Extract date in Ukraine timezone for daily aggregation
    df['date_local'] = df['started_at_local'].dt.date
    
    return df

def aggregate_daily_alerts(df):
    """Aggregates alert counts daily for Ukraine (nationwide) and Kyiv specifically."""
    # List unique regions to assist EDA debugging
    regions = df['region'].dropna().unique()
    print(f"Total unique regions in dataset: {len(regions)}")
    
    # Filter for Kyiv. Region title for Kyiv typically contains 'Kyiv' or 'Kyiv Oblast' or 'Kyiv City'
    # We will look for matches containing 'Kyiv' (case insensitive)
    kyiv_mask = df['region'].str.contains('Kyiv', case=False, na=False)
    
    # Nationwide daily count
    nationwide_daily = df.groupby('date_local').size().rename('nationwide_alerts')
    
    # Kyiv daily count
    kyiv_daily = df[kyiv_mask].groupby('date_local').size().rename('kyiv_alerts')
    
    # Combine into a single daily DataFrame
    daily_df = pd.merge(nationwide_daily, kyiv_daily, left_index=True, right_index=True, how='outer').fillna(0)
    daily_df.index = pd.to_datetime(daily_df.index)
    daily_df = daily_df.sort_index()
    
    # Ensure there are no gaps in the date index
    full_date_idx = pd.date_range(start=daily_df.index.min(), end=daily_df.index.max(), freq='D')
    daily_df = daily_df.reindex(full_date_idx, fill_value=0)
    daily_df.index.name = 'date'
    
    print(f"Aggregated daily alerts from {daily_df.index.min().date()} to {daily_df.index.max().date()}.")
    return daily_df

if __name__ == "__main__":
    df = load_clean_data()
    print("Preview of cleaned dataset:")
    print(df.head())
    print("\nUnique regions in dataset:")
    print(df['region'].value_counts().head(15))
    
    daily = aggregate_daily_alerts(df)
    print("\nPreview of daily aggregated alerts:")
    print(daily.head())
    print(daily.tail())
