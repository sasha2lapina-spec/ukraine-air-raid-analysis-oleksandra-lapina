import pandas as pd
import numpy as np
import ephem
import openmeteo_requests
import requests_cache
from retry import retry
from pytrends.request import TrendReq
import time
from telegram_scraper import scrape_zelenskyy_intel

def get_moon_phase(date_index):
    """
    Calculates the Moon's illumination fraction (0.0 to 1.0) for a given sequence of dates.
    """
    print("Calculating Moon phases...")
    moon = ephem.Moon()
    illuminations = []
    
    for dt in date_index:
        # ephem takes dates in UTC string format or python datetime
        observer = ephem.Observer()
        observer.date = dt
        moon.compute(observer)
        illuminations.append(moon.moon_phase)
        
    df = pd.DataFrame(index=date_index)
    df['moon_illumination'] = illuminations
    return df

def get_weather_data(start_date, end_date, lat=50.4501, lon=30.5234):
    """
    Fetches daily historical weather data for a location (Kyiv by default).
    Returns temperature, precipitation, and cloud cover.
    """
    print(f"Fetching historical weather data from {start_date} to {end_date}...")
    
    # Setup the Open-Meteo API client with cache and retry on error
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_strategy = Retry(total=5, backoff_factor=0.2)
    adapter = HTTPAdapter(max_retries=retry_strategy)
    cache_session.mount("http://", adapter)
    cache_session.mount("https://", adapter)
    
    openmeteo = openmeteo_requests.Client(session=cache_session)
    
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.strftime('%Y-%m-%d'),
        "end_date": end_date.strftime('%Y-%m-%d'),
        "daily": ["temperature_2m_mean", "precipitation_sum", "cloudcover_mean"],
        "timezone": "Europe/Kyiv"
    }
    
    try:
        responses = openmeteo.weather_api(url, params=params)
        response = responses[0]
        daily = response.Daily()
        
        daily_data = {"date": pd.date_range(
            start=pd.to_datetime(daily.Time(), unit="s", utc=True),
            end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=daily.Interval()),
            inclusive="left"
        )}
        
        daily_data["temperature_2m_mean"] = daily.Variables(0).ValuesAsNumpy()
        daily_data["precipitation_sum"] = daily.Variables(1).ValuesAsNumpy()
        daily_data["cloudcover_mean"] = daily.Variables(2).ValuesAsNumpy()
        
        df = pd.DataFrame(data=daily_data)
        # Ensure date index matches exactly (date only, no time)
        df['date'] = pd.to_datetime(df['date']).dt.date
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
        return df
    except Exception as e:
        print(f"Warning: Failed to fetch weather data: {e}")
        # Return empty dataframe to allow pipeline to continue gracefully
        return pd.DataFrame(index=pd.date_range(start=start_date, end=end_date))

def get_google_trends(keywords, start_date, end_date):
    """
    Fetches daily Google Trends search interest for given keywords in Ukraine.
    Keywords might include "Трамп Україна" (Trump Ukraine), "переговори" (negotiations), "DeepStateMap".
    """
    print(f"Fetching Google Trends data for {len(keywords)} keywords...")
    
    # We fetch data in smaller chunks to avoid rate limits and too much aggregation
    pytrends = TrendReq(hl='uk-UA', tz=-120)
    
    timeframe = f"{start_date.strftime('%Y-%m-%d')} {end_date.strftime('%Y-%m-%d')}"
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # 1. Fetch General Web Search
            pytrends.build_payload(keywords, cat=0, timeframe=timeframe, geo='UA', gprop='')
            web_data = pytrends.interest_over_time()
            if not web_data.empty and 'isPartial' in web_data.columns:
                web_data = web_data.drop(columns=['isPartial'])
            
            # 2. Fetch News Search
            pytrends.build_payload(keywords, cat=0, timeframe=timeframe, geo='UA', gprop='news')
            news_data = pytrends.interest_over_time()
            if not news_data.empty and 'isPartial' in news_data.columns:
                news_data = news_data.drop(columns=['isPartial'])
                
            # Combine them with suffixes
            web_data = web_data.add_suffix('_web_search')
            news_data = news_data.add_suffix('_news_search')
            
            combined_data = web_data.join(news_data, how='outer')
            return combined_data
            
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = (2 ** attempt) * 5
                print(f"Pytrends rate limit hit. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"Warning: Failed to fetch Google Trends data after {max_retries} attempts: {e}")
                return pd.DataFrame()

def build_external_features(daily_df):
    """
    Master function to compile all external data to merge with the alert counts.
    """
    start_date = daily_df.index.min()
    end_date = daily_df.index.max()
    date_index = daily_df.index
    
    # 1. Moon Phase
    moon_df = get_moon_phase(date_index)
    
    # 2. Weather
    weather_df = get_weather_data(start_date, end_date)
    
    # 3. Google Trends (using proxy keywords)
    # Using 'DeepStateMap' for front line intensity, 'переговори' for peace talks, 'Трамп Україна' for Trump.
    # Note: Fetching 3 keywords might be rate limited. We'll try gracefully.
    trends_keywords = ['DeepStateMap', 'переговори', 'Трамп']
    trends_df = get_google_trends(trends_keywords, start_date, end_date)
    
    # Merge all
    external_df = pd.DataFrame(index=date_index)
    
    # Left join moon
    external_df = external_df.join(moon_df, how='left')
    
    # Left join weather
    if not weather_df.empty:
        # Forward fill in case of missing days
        external_df = external_df.join(weather_df, how='left').ffill().bfill()
        
    # Left join trends
    if not trends_df.empty:
        external_df = external_df.join(trends_df, how='left').fillna(0)
    else:
        # Fallback if rate limited
        for kw in trends_keywords:
            external_df[kw + '_web_search'] = 0.0
            external_df[kw + '_news_search'] = 0.0
            
    # --- 4. Fetch Telegram Intelligence ---
    telegram_df = scrape_zelenskyy_intel(max_pages=5)
    if not telegram_df.empty:
        external_df = external_df.join(telegram_df, how='left')
    
    # Fill missing Telegram flags with 0
    if 'telegram_threat_flag' in external_df.columns:
        external_df['telegram_threat_flag'] = external_df['telegram_threat_flag'].fillna(0.0)
    else:
        external_df['telegram_threat_flag'] = 0.0
        
    return external_df

def get_weather_forecast(lat=50.4501, lon=30.5234, days=10):
    """
    Fetches daily weather forecast for a location.
    Returns temperature, precipitation, and cloud cover.
    """
    print(f"Fetching {days}-day weather forecast...")
    
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_strategy = Retry(total=5, backoff_factor=0.2)
    adapter = HTTPAdapter(max_retries=retry_strategy)
    cache_session.mount("http://", adapter)
    cache_session.mount("https://", adapter)
    
    openmeteo = openmeteo_requests.Client(session=cache_session)
    
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": ["temperature_2m_mean", "precipitation_sum", "cloudcover_mean"],
        "timezone": "Europe/Kyiv",
        "forecast_days": days
    }
    
    try:
        responses = openmeteo.weather_api(url, params=params)
        response = responses[0]
        daily = response.Daily()
        
        daily_data = {"date": pd.date_range(
            start=pd.to_datetime(daily.Time(), unit="s", utc=True),
            end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=daily.Interval()),
            inclusive="left"
        )}
        
        daily_data["temperature_2m_mean"] = daily.Variables(0).ValuesAsNumpy()
        daily_data["precipitation_sum"] = daily.Variables(1).ValuesAsNumpy()
        daily_data["cloudcover_mean"] = daily.Variables(2).ValuesAsNumpy()
        
        df = pd.DataFrame(data=daily_data)
        df['date'] = pd.to_datetime(df['date']).dt.date
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
        return df
    except Exception as e:
        print(f"Warning: Failed to fetch weather forecast: {e}")
        return pd.DataFrame()

if __name__ == "__main__":
    # Quick test
    dates = pd.date_range("2023-01-01", "2023-01-10")
    dummy_df = pd.DataFrame(index=dates)
    ext_df = build_external_features(dummy_df)
    print(ext_df)
