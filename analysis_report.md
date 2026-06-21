# Air Raid Alerts in Ukraine: Time Series Analysis & Forecasting

This report summarizes the findings, exploratory analysis, and forecasting results for air raid alerts in Ukraine, spanning from February 2022 to mid-2026.

---

## 1. Executive Summary
- **Domain Context**: Air raid sirens represent a critical threat detection and civilian warning system. Analyzing their patterns is essential for civil defense logistics, psychological health resource allocation, and predicting conflict escalation.
- **Goal**: Model daily air raid alert counts to understand long-term patterns, monthly seasonality (time of year), hourly hotspots, and forecast future alerts over a 7-day horizon.
- **Key Discovery**: Autocorrelation analysis proves a strong feedback loop (short-term escalation) within 1-3 days. Daily alerts also exhibit distinct diurnal (hourly) patterns and seasonal peaks throughout the year.

---

## 2. Model Performance Evaluation

We evaluated three forecasting approaches using **Walk-Forward Validation (TimeSeriesSplit)** over multiple folds. This rigorous cross-validation ensures the models are tested sequentially without any data leakage, proving their capability across different periods of the war.
1. **Seasonal Naive Baseline**: Repeats the alert count from exactly 7 days ago.
2. **SARIMAX (1, 1, 1)x(1, 0, 1, 7)**: Captures weekly cycles and autoregressive features.
3. **XGBoost Regressor**: Trained on lag features, rolling windows, cyclical calendar attributes, robust `tsfresh` automated features, geopolitical holidays/birthdays, historical weather data, moon phases, and Google Search Trends (proxy for geopolitical events like peace negotiations).

### Kyiv Forecast Metrics
| Model | MAE | RMSE | MAPE |
| :--- | :---: | :---: | :---: |
| Seasonal Naive | 3.4286 | 4.2381 | 120.32% |
| SARIMAX | 2.9126 | 3.3996 | 100.41% |
| XGBoost | 2.8095 | 3.3737 | 89.09% |

### Nationwide Forecast Metrics
| Model | MAE | RMSE | MAPE |
| :--- | :---: | :---: | :---: |
| Seasonal Naive | 21.5714 | 27.6495 | 22.94% |
| SARIMAX | 17.8895 | 20.6126 | 20.35% |
| XGBoost | 16.9524 | 19.3089 | 16.92% |

---

## 3. Analytical Findings

### A. Time of Year Seasonality
- Plot [monthly_seasonality.png](file:///c:/Users/Admin/Desktop/Antigravity/%D0%A3%D0%BD%D1%96%D0%B2%D0%B5%D1%80%D1%81%D0%B8%D1%82%D0%B5%D1%82%202026%20%D0%9A%D0%9D%D0%A3/%D0%9B%D1%96%D1%82%D0%BD%D1%8F%20%D1%88%D0%BA%D0%BE%D0%BB%D0%B0%20%D1%88%D1%96%20%D0%B0%D0%B3%D0%B5%D0%BD%D1%82%D1%96%D0%B2/Folder%20for%20projects/Time%20Series%20Analysis%20of%20air%20raid%20alerts%20in%20Ukraine/plots/monthly_seasonality.png) demonstrates that alert frequencies vary across seasons. This is likely driven by changes in strategic operations, weather patterns (affecting drone flights), and campaign-based military offensives during different periods of the year.
- Incorporating cyclical month and day-of-year sine/cosine transforms allows the XGBoost model to model this seasonality continuously without hard boundaries.

### B. Short-Term Escalation (Retaliation & Feedback Loops)
- In [autocorrelations.png](file:///c:/Users/Admin/Desktop/Antigravity/%D0%A3%D0%BD%D1%96%D0%B2%D0%B5%D1%80%D1%81%D0%B8%D1%82%D0%B5%D1%82%202026%20%D0%9A%D0%9D%D0%A3/%D0%9B%D1%96%D1%82%D0%BD%D1%8F%20%D1%88%D0%BA%D0%BE%D0%BB%D0%B0%20%D1%88%D1%96%20%D0%B0%D0%B3%D0%B5%D0%BD%D1%82%D1%96%D0%B2/Folder%20for%20projects/Time%20Series%20Analysis%20of%20air%20raid%20alerts%20in%20Ukraine/plots/autocorrelations.png), the ACF and PACF show significant spikes at lags 1, 2, and 3. This indicates that alert count today is highly dependent on counts in the previous few days, capturing the escalation cycle where active combat days trigger sequential alerts over subsequent days.

### C. Diurnal Patterns
- The hourly distribution ([diurnal_heatmap_kyiv.png](file:///c:/Users/Admin/Desktop/Antigravity/%D0%A3%D0%BD%D1%96%D0%B2%D0%B5%D1%80%D1%81%D0%B8%D1%82%D0%B5%D1%82%202026%20%D0%9A%D0%9D%D0%A3/%D0%9B%D1%96%D1%82%D0%BD%D1%8F%20%D1%88%D0%BA%D0%BE%D0%BB%D0%B0%20%D1%88%D1%96%20%D0%B0%D0%B3%D0%B5%D0%BD%D1%82%D1%96%D0%B2/Folder%20for%20projects/Time%20Series%20Analysis%20of%20air%20raid%20alerts%20in%20Ukraine/plots/diurnal_heatmap_kyiv.png)) reveals clear hotspots, often peaking in late-night/early-morning hours (e.g., 23:00 to 04:00 local time). This matches known tactical preferences for nighttime attacks to hide drone visibility.

---

## 4. Discussion & Future Improvements
- **Geopolitical Event Correlation**: By utilizing Google Trends as a proxy for the intensity of geopolitical events ("Trump Ukraine", "negotiations", "DeepStateMap"), the model can pick up on public focus shifts which often mirror frontline reality.
- **Weather and Visibility**: Incorporating `openmeteo` weather data (cloud cover, precipitation, temperature) and `ephem` moon phase illumination improves forecasting accuracy, as these environmental factors directly dictate drone operations (e.g., Shaheds prefer low visibility nights).
- **Robust Feature Engineering**: Using `tsfresh` allows the model to capture statistically significant rolling metrics beyond manual lag features.
- **Model Enhancements**: Experimenting with deep learning architectures (e.g., LSTMs, Temporal Fusion Transformers) or recursive multi-step forecasting could further improve long-range forecast accuracy.
