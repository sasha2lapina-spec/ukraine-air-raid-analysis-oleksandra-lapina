import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Ensure styles look premium and modern
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
sns.set_theme(style="whitegrid", palette="muted")

PLOTS_DIR = "plots"

def ensure_plots_dir():
    if not os.path.exists(PLOTS_DIR):
        os.makedirs(PLOTS_DIR)
        print(f"Created plots directory: {PLOTS_DIR}")

def plot_alert_frequency(daily_df):
    """Plots daily air raid alert frequency over time for Kyiv and nationwide."""
    ensure_plots_dir()
    plt.figure(figsize=(14, 7), dpi=300)
    
    # 30-day rolling mean to smooth the series and show long-term trends
    plt.plot(daily_df.index, daily_df['nationwide_alerts'], alpha=0.3, color='steelblue', label='Nationwide (Daily)')
    plt.plot(daily_df.index, daily_df['nationwide_alerts'].rolling(30).mean(), color='navy', linewidth=2, label='Nationwide (30-day MA)')
    
    plt.plot(daily_df.index, daily_df['kyiv_alerts'], alpha=0.3, color='orange', label='Kyiv (Daily)')
    plt.plot(daily_df.index, daily_df['kyiv_alerts'].rolling(30).mean(), color='darkorange', linewidth=2, label='Kyiv (30-day MA)')
    
    plt.title('Daily Air Raid Alert Frequency in Ukraine (2022 - 2026)', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Number of Alerts', fontsize=12)
    plt.legend(frameon=True, facecolor='white', edgecolor='none')
    plt.tight_layout()
    
    plot_path = os.path.join(PLOTS_DIR, 'alert_frequency_trends.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"Saved trend plot to: {plot_path}")

def plot_diurnal_weekly_patterns(df, region_name="Kyiv"):
    """Plots heatmap of alerts by hour of day and day of week."""
    ensure_plots_dir()
    
    # Filter for the target region if specified, otherwise nationwide
    if region_name:
        mask = df['region'].str.contains(region_name, case=False, na=False)
        region_df = df[mask].copy()
        title_suffix = f"in {region_name}"
        filename = f'diurnal_heatmap_{region_name.lower().replace(" ", "_")}.png'
    else:
        region_df = df.copy()
        title_suffix = "Nationwide"
        filename = 'diurnal_heatmap_nationwide.png'
        
    if region_df.empty:
        print(f"No alert data found for heatmap of region: {region_name}")
        return

    # Extract hour of day and day of week
    region_df['hour'] = region_df['started_at_local'].dt.hour
    region_df['day_name'] = region_df['started_at_local'].dt.day_name()
    
    # Pivot table to count alerts by day of week and hour
    pivot = region_df.groupby(['day_name', 'hour']).size().unstack(fill_value=0)
    
    # Sort days of the week chronologically
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    pivot = pivot.reindex(day_order)
    
    plt.figure(figsize=(14, 6), dpi=300)
    sns.heatmap(pivot, cmap='YlOrRd', cbar_kws={'label': 'Alert Count'}, linewidths=0.5)
    
    plt.title(f'Air Raid Alert Density by Day and Hour {title_suffix}', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Hour of Day (Ukraine Local Time)', fontsize=12)
    plt.ylabel('Day of Week', fontsize=12)
    plt.tight_layout()
    
    plot_path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"Saved diurnal heatmap to: {plot_path}")

def plot_monthly_seasonality(daily_df):
    """Plots monthly average alert counts to inspect time-of-year seasonality."""
    ensure_plots_dir()
    
    monthly_df = daily_df.copy()
    monthly_df['month'] = monthly_df.index.month
    monthly_df['month_name'] = monthly_df.index.strftime('%b')
    
    # Group by month and calculate mean and std
    monthly_stats = monthly_df.groupby(['month', 'month_name'])['nationwide_alerts'].agg(['mean', 'std']).reset_index()
    monthly_kyiv = monthly_df.groupby(['month', 'month_name'])['kyiv_alerts'].agg(['mean', 'std']).reset_index()
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=300, sharey=False)
    
    # Nationwide Monthly Seasonality
    sns.barplot(data=monthly_stats, x='month_name', y='mean', ax=axes[0], color='steelblue', alpha=0.85)
    axes[0].errorbar(x=range(12), y=monthly_stats['mean'], yerr=monthly_stats['std']/np.sqrt(5), fmt='none', color='navy', capsize=4) # Standard error of mean
    axes[0].set_title('Nationwide Daily Alerts: Monthly Average', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Month', fontsize=11)
    axes[0].set_ylabel('Mean Alerts / Day', fontsize=11)
    
    # Kyiv Monthly Seasonality
    sns.barplot(data=monthly_kyiv, x='month_name', y='mean', ax=axes[1], color='orange', alpha=0.85)
    axes[1].errorbar(x=range(12), y=monthly_kyiv['mean'], yerr=monthly_kyiv['std']/np.sqrt(5), fmt='none', color='darkorange', capsize=4)
    axes[1].set_title("Kyiv Daily Alerts: Monthly Average", fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Month', fontsize=11)
    axes[1].set_ylabel('Mean Alerts / Day', fontsize=11)
    
    plt.suptitle('Monthly Seasonality Analysis (Time of Year Effects)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    plot_path = os.path.join(PLOTS_DIR, 'monthly_seasonality.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"Saved monthly seasonality plot to: {plot_path}")

def plot_durations_distribution(df, region_name="Kyiv"):
    """Plots the distribution of alert durations (in minutes)."""
    ensure_plots_dir()
    plt.figure(figsize=(10, 6), dpi=300)
    
    mask = df['region'].str.contains(region_name, case=False, na=False)
    kyiv_durations = df[mask]['duration_min'].dropna()
    nationwide_durations = df['duration_min'].dropna()
    
    # We clip outliers for better visualization (alerts longer than 6 hours / 360 mins)
    sns.kdeplot(nationwide_durations, fill=True, color='steelblue', label='Nationwide', clip=(0, 360))
    sns.kdeplot(kyiv_durations, fill=True, color='orange', label='Kyiv', clip=(0, 360))
    
    plt.title('Air Raid Alert Duration Distribution (Clipped at 6 Hours)', fontsize=15, fontweight='bold', pad=15)
    plt.xlabel('Alert Duration (minutes)', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.legend(frameon=True)
    plt.tight_layout()
    
    plot_path = os.path.join(PLOTS_DIR, 'duration_distributions.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"Saved duration distribution plot to: {plot_path}")

def plot_autocorrelations(daily_df):
    """Plots ACF and PACF for Kyiv alerts to mathematically study short-term retaliation/escalation patterns."""
    ensure_plots_dir()
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=300)
    
    # Nationwide ACF & PACF
    plot_acf(daily_df['nationwide_alerts'], lags=30, ax=axes[0, 0], color='navy', title='Nationwide Alerts ACF')
    plot_pacf(daily_df['nationwide_alerts'], lags=30, ax=axes[0, 1], color='navy', title='Nationwide Alerts PACF')
    
    # Kyiv ACF & PACF
    plot_acf(daily_df['kyiv_alerts'], lags=30, ax=axes[1, 0], color='darkorange', title='Kyiv Alerts ACF')
    plot_pacf(daily_df['kyiv_alerts'], lags=30, ax=axes[1, 1], color='darkorange', title='Kyiv Alerts PACF')
    
    plt.suptitle('Autocorrelation & Partial Autocorrelation Analysis (Lags 1-30)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    plot_path = os.path.join(PLOTS_DIR, 'autocorrelations.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"Saved autocorrelation plots to: {plot_path}")

def plot_regional_ranking(df):
    """Plots the top regions by count of alerts and cumulative duration."""
    ensure_plots_dir()
    
    # Exclude rows without valid region title
    df_clean = df.dropna(subset=['region'])
    
    # Group by region
    regional_counts = df_clean['region'].value_counts().head(15).reset_index()
    regional_counts.columns = ['region', 'count']
    
    # Group by region for cumulative duration (in hours)
    regional_dur = df_clean.groupby('region')['duration_min'].sum().divide(60).sort_values(ascending=False).head(15).reset_index()
    regional_dur.columns = ['region', 'duration_hours']
    
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), dpi=300)
    
    sns.barplot(data=regional_counts, y='region', x='count', ax=axes[0], palette='viridis')
    axes[0].set_title('Top 15 Regions: Total Alert Count', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Number of Alerts', fontsize=11)
    axes[0].set_ylabel('Region', fontsize=11)
    
    sns.barplot(data=regional_dur, y='region', x='duration_hours', ax=axes[1], palette='rocket')
    axes[1].set_title('Top 15 Regions: Cumulative Alert Duration (Hours)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Total Alert Hours', fontsize=11)
    axes[1].set_ylabel('', fontsize=11)
    
    plt.suptitle('Regional Vulnerability Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    plot_path = os.path.join(PLOTS_DIR, 'regional_rankings.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"Saved regional rankings plot to: {plot_path}")

def run_all_eda(df, daily_df):
    """Orchestrates the entire EDA pipeline."""
    print("Starting EDA visualizations...")
    plot_alert_frequency(daily_df)
    plot_diurnal_weekly_patterns(df, region_name="Kyiv")
    plot_diurnal_weekly_patterns(df, region_name=None)
    plot_monthly_seasonality(daily_df)
    plot_durations_distribution(df, region_name="Kyiv")
    plot_autocorrelations(daily_df)
    plot_regional_ranking(df)
    print("EDA visualization generation completed successfully.")

if __name__ == "__main__":
    from data_loader import load_clean_data, aggregate_daily_alerts
    df = load_clean_data()
    daily_df = aggregate_daily_alerts(df)
    run_all_eda(df, daily_df)
