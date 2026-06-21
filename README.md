# 🇺🇦 Ukraine Air Raid Alert Forecaster

An end-to-end Machine Learning pipeline designed to forecast the daily volume of air raid alerts across Ukraine. Built for the Stage 2 Defense Analytics Application.

## 🧠 Project Architecture

This project strictly adheres to professional Time Series and Data Science standards:
1. **No Data Leakage**: Evaluated using Walk-Forward Validation (`TimeSeriesSplit`). The model is never allowed to peek at the future during testing.
2. **Dynamic Live Intelligence**: Instead of relying purely on historical numbers, the pipeline dynamically scrapes the live web for present-day indicators:
   - **Lachen Writes Telegram Scraper**: Scrapes tactical front-line intelligence (e.g., looking for "тривога", "наступ").
   - **Google Trends**: Monitors Ukrainian search interest in geopolitical keywords (e.g., "DeepStateMap", "Trump").
   - **Open-Meteo API**: Fetches real-time cloud cover and weather conditions (which dictate drone strike viability).
3. **True Future Forecasting (Recursive)**: After validating historical accuracy, the model shifts its target variable to execute a 7-day recursive future forecast, providing an actual prediction for the upcoming week.

## 🚀 How to Run

1. Open your terminal (Command Prompt / PowerShell).
2. Navigate to the project directory.
3. Activate the virtual environment:
   ```cmd
   venv\Scripts\activate
   ```
4. Run the master pipeline:
   ```cmd
   python src\main.py
   ```

## 📊 Outputs

The pipeline generates several artifacts automatically:
- **`plots/`**: High-resolution PNGs of diurnal heatmaps, trend frequencies, and actual vs forecast comparisons.
- **`data/target_feature_correlations.csv`**: A tracked correlation matrix verifying which external features (moon phase, weather, intel) are mathematically impacting the alert volume.
- **`analysis_report.md`**: A generated summary of the findings.
- **Terminal Output**: A live-updating 7-Day Future Forecast table complete with `[!!! TELEGRAM INTEL ACTIVE !!!]` warning flags if tactical threats are detected.

---
*Built with XGBoost, BeautifulSoup4, PyTrends, and Pandas.*
