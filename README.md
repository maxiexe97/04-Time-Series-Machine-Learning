# Time-Series Machine Learning — Electrical Load Forecasting

Applied machine learning project exploring whether historical electrical consumption data can be used to forecast future demand, as a first step toward risk/anomaly indicators for electrical equipment. The work progresses from a basic LSTM on a public reference dataset to a multivariate, feature-engineered forecasting model, and then to an attempt at applying the same approach to real telemetry data.

## Motivation

The original goal was practical, not academic: investigating machine learning as a tool to anticipate abnormal behavior in electrical equipment (e.g. transformers) requires enough historical data to learn from. This project is the experimentation ground where that hypothesis was tested — starting with a well-known public consumption dataset to define a working modeling approach, then attempting to apply it to real field data.

This project is conceptually linked to [**01 — Industrial Transformer Digital Twin**](https://github.com/maxiexe97/01-Industrial-Transformer-Digital-Twin/tree/main): when the real-data experiment here (see Phase 2 below) showed that the available history was too short to be useful, the response was to build a digital twin capable of generating a larger, representative operating dataset for future predictive modeling.

```
Physical sensing → Telemetry → Data acquisition → Digital modeling → Time-series analysis → Machine Learning → Risk-oriented analysis
```

## Phase 1 — Model Selection on a Public Reference Dataset (`Consumos03`)

Before working with real (and limited) field data, the modeling approach was defined and validated on a public dataset: the UCI/Kaggle *Individual Household Electric Power Consumption* dataset (minute-level readings). This phase's goal was to settle on an architecture and preprocessing pipeline, not to produce a production model.

**Preprocessing:** the minute-level series was resampled to hourly averages to reduce noise (~34,168 hourly samples, ≈3.9 years of data after cleaning), then converted into a supervised learning problem using sliding windows (N past hours → next hour).

<p align="center">
  <img src="docs/images/01-consumo-horario-overview.png" alt="Hourly-averaged power consumption series" width="800">
</p>

<p align="center">
  <img src="docs/images/02-ventana-temporal-ejemplo.png" alt="Example of a 24-hour sliding window used as model input" width="700">
</p>

**Experiments (in order):**

| Step | Setup | Result |
|---|---|---|
| 1. Baseline LSTM | 1 layer (50 units), 24 h window, univariate, raw (unscaled) values, 10 epochs | Test MAE ≈ **0.359 kW** |
| 2. Normalization + deeper network | MinMaxScaler on the series, 72 h window, 2-layer LSTM (64 → 32 units) | Final validation loss (MSE, normalized scale) ≈ **0.0061**. Test MAE not captured in this run. |
| 3. + Calendar features | Added `hour` and `dayofweek` (linearly encoded) as extra inputs, all features scaled, 72 h window, single-layer LSTM (64 units) | Test MAE ≈ **0.0543** (normalized scale) |
| 4. + Cyclical encoding (final) | Replaced linear hour/day encoding with sin/cos pairs (5 input features total), same window and LSTM size | Test MAE ≈ **0.0561** (normalized scale) |

> **Note on comparability:** step 1's error is in raw kW; steps 2–4 are on MinMax-scaled data (0–1 range), so they are not directly comparable to step 1 in absolute terms, and step 3 vs. 4 are the only two results measured on an equivalent basis. Cyclical encoding (step 4) did not reduce test MAE further in this run — the reason it was kept as the final approach is that it produced a cleaner multivariate representation of daily/weekly seasonality and allowed predictions to be reliably inverse-transformed back into real kW units for interpretation, which the next step builds on.

<p align="center">
  <img src="docs/images/03-lstm-final-vs-real-kw.png" alt="Final model: predicted vs real consumption, inverse-transformed to kW" width="800">
</p>

**From forecasting to a risk indicator:** with the final model's predictions converted back to kW, a fixed threshold (2.0 kW) was overlaid on the real-vs-predicted curve as an exploratory way to flag potential overload conditions — a first, simple step toward the kind of risk indicator the project set out to investigate.

<p align="center">
  <img src="docs/images/04-riesgo-umbral-detalle.png" alt="Real vs predicted consumption with a fixed overload-risk threshold" width="800">
</p>

## Phase 2 — Applying the Approach to Real Data (`SmartSET004`)

The same forecasting logic was then tested against real electrical telemetry: three-phase voltages and currents, accumulated and instantaneous active/reactive power, and auxiliary fields (temperature, signal quality) polled roughly every 15 minutes. The target variable was instantaneous active power (`PAI`). The available history for this dataset was short — **879 records spanning about 10 days**.

<p align="center">
  <img src="docs/images/05-smartset004-serie-real-corta.png" alt="Real instantaneous active power series — about 10 days of data" width="800">
</p>

Given the small dataset, the approach here shifted from LSTM to a `GradientBoostingRegressor` with hand-built features: hour of day, day of week, and autoregressive lags. Every experiment was benchmarked against a naive persistence baseline (i.e., "the next value will equal the current one"), not just judged by MAE/R² in isolation:

| Attempt | Horizon & features | Model MAE / R² | Naive baseline MAE |
|---|---|---|---|
| 1 | 1 hour ahead, lags 1–4 | MAE 0.0247 / R² 0.5157 | 0.0194 (persistence) — **naive wins** |
| 2 | 15 min ahead, + lag96 (same time yesterday) | MAE 0.0131 / R² 0.8836 | 0.0103 (persistence) — **naive wins**; 0.0422 ("yesterday") — model wins |
| 3 | 1 hour ahead, + lag96 + lag192, larger ensemble | MAE 0.0271 / R² 0.5432 | 0.0191 (persistence) — **naive wins**; 0.0460 ("yesterday") — model wins |

In all three attempts the model failed to beat a trivial persistence baseline. The higher R² in attempt 2 is misleading in isolation — it does not translate into a practically useful forecast once compared against the naive benchmark.

<p align="center">
  <img src="docs/images/06-smartset004-prediccion-final-fallida.png" alt="Final GradientBoostingRegressor attempt: prediction tracks recent values rather than the underlying pattern" width="800">
</p>

The conclusion drawn at the time (consistent with the ~10-day data span visible in the raw series) was that the dataset was too short to capture meaningful daily/weekly consumption patterns, not that the modeling approach itself was flawed. This result is what motivated moving to the **Industrial Transformer Digital Twin** project: generating a larger, representative synthetic dataset to have enough history to revisit this forecasting approach properly.

## Technologies

- **Language / environment:** Python, Google Colab (Google Drive as data source)
- **Data handling:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Classical ML:** scikit-learn (`MinMaxScaler`, `train_test_split`, `GradientBoostingRegressor`, `mean_absolute_error`, `r2_score`)
- **Deep learning:** TensorFlow / Keras (`Sequential`, `LSTM`, `Dense`)

## What This Demonstrates

- End-to-end time-series ML workflow: resampling, windowing, train/test splitting with temporal order preserved (`shuffle=False`), feature scaling, and inverse-transforming predictions back to physical units.
- Feature engineering for time series: calendar features (hour, day of week) and their improvement via cyclical (sin/cos) encoding, plus autoregressive lag features for a tree-based model.
- Iterative model development: each step's change (normalization, depth, features, encoding) is isolated and evaluated on its own, rather than jumping straight to a final architecture.
- Rigorous evaluation discipline: benchmarking every model against a naive persistence baseline, which is what correctly exposed that the `SmartSET004` models were not actually useful despite an apparently high R² in one case.
- Practical judgment: recognizing a data-scarcity failure mode and responding with a data-generation strategy (the digital twin project) rather than over-tuning a model against insufficient data.

## Repository Structure

```
README.md
notebooks/
├── Consumos03.ipynb     # Phase 1 — model selection on public dataset (LSTM)
└── SmartSET004.ipynb    # Phase 2 — real telemetry data (GradientBoostingRegressor)
docs/
└── images/              # key result plots referenced above
```

## Known Limitations / Open Points

- The real-data experiment (`SmartSET004`) covers only ~10 days; no conclusions about longer-term seasonality (weekly/monthly patterns) can be drawn from it.
- The exact physical meaning of some fields in the real dataset (e.g. `TI`/`TE`, `CAA`/`CAB`/`CAC`) is based on the author's working assumptions noted in the notebook, not on external documentation.
- No hyperparameter search was performed; model sizes/epochs were chosen manually per iteration.

## Related Projects

- [**01 — Industrial Transformer Digital Twin**](https://github.com/maxiexe97/01-Industrial-Transformer-Digital-Twin/tree/main) — generates representative operating data, motivated directly by the data-scarcity result in Phase 2 of this project.
- [**02 — Low-Power LoRa Sensor Node**](https://github.com/maxiexe97/02-Low-Power-LoRa-Sensor-Node) — one of the field data sources feeding the broader telemetry/data pipeline this project sits downstream of.
