# ARIMA Analysis: Learning Time Series Forecasting

Two Jupyter notebooks that work through time series forecasting in Python, from checking stationarity to fitting ARIMA, SARIMA and SARIMAX models, and finally comparing them with a Random Forest.

This is a learning repository. The notebooks keep their outputs, so you can read the results on GitHub without running anything.

## What's inside

| Notebook | Data | What it covers |
| --- | --- | --- |
| [Web traffic Timeseries.ipynb](Web%20traffic%20Timeseries.ipynb) | `website_data.csv`, 393 observations of website traffic | The full manual ARIMA workflow: log transform, stationarity checks, choosing `p`, `d`, `q`, residual diagnostics, forecasting, and a comparison with `auto_arima` |
| [Monthly sales Timeseries_generated_data.ipynb](Monthly%20sales%20Timeseries_generated_data.ipynb) | 36 months of shampoo sales, hard-coded in the notebook, plus a synthetic `Marketing_Spend` column | ARIMA, `auto_arima`, seasonal ARIMA, SARIMAX with an exogenous variable, residual diagnostics, and a Random Forest with lag features |

The second notebook opens with a written summary of the theory (stationarity, lags, differencing, the ADF test, and what each ARIMA parameter means), which is a good place to start if the terms are new.

## Notebook 1: Web traffic

The notebook follows five steps on a single series, holding out the last 30 observations as a test set.

1. **Explore and transform.** The series is log-transformed to stabilise its variance.
2. **Check stationarity** in three ways: the time series plot, the ACF and PACF plots, and the Augmented Dickey-Fuller (ADF) test.
3. **Difference the series.** The ADF p-value drops from 0.241 (non-stationary) to 0.022 (stationary) after one round of differencing, so `d = 1`.
4. **Fit ARIMA(2,1,0)** with `statsmodels`, then check that the residuals look like white noise.
5. **Forecast and evaluate** against the test set, and compare with the model that `pmdarima.auto_arima` selects.

### Results

| Model | How it was chosen | AIC | MAE | MAPE | RMSE |
| --- | --- | --- | --- | --- | --- |
| ARIMA(2,1,0) | Manually, from the ACF and PACF plots | -2186.7 | 0.145 | 1.72% | 0.151 |
| ARIMA(5,1,0) | `auto_arima` (non-seasonal, full search) | -2200.7 | 0.219 | 2.60% | 0.233 |

Errors are measured on the log-transformed values over the 30-observation test set.

`auto_arima` found a model with a lower AIC, but the simpler manual model forecast the test set more accurately. A better in-sample fit did not mean a better forecast here.

![Web traffic on a log scale, with the manual and auto ARIMA forecasts over the last 30 observations](images/web-traffic-forecast.png)

## Notebook 2: Monthly sales

This notebook uses the shampoo sales series (36 monthly observations) and builds up the model family one step at a time.

1. **Stationarity.** The raw series is non-stationary (ADF statistic 3.06, p = 1.00). After first differencing, the statistic is -7.25 (p < 0.001), so `d = 1`.
2. **Manual ARIMA(1,1,1)**, with `p` and `q` read from the PACF and ACF plots, and a 5-month forecast.
3. **`auto_arima`**, which searches by AIC and selects ARIMA(1,1,2).
4. **Seasonal ARIMA** with `m = 12`, which selects ARIMA(1,1,1)(0,0,1)[12].
5. **SARIMAX**, adding `Marketing_Spend` as an exogenous variable.
6. **Residual diagnostics** with `plot_diagnostics()`.
7. **Random Forest** using marketing spend and two sales lags as features, followed by a recursive 12-month forecast.

### Results

Models fitted on all 36 months:

| Model | AIC |
| --- | --- |
| ARIMA(1,1,1), manual | 406.8 |
| ARIMA(1,1,2), `auto_arima` | 401.5 |
| ARIMA(1,1,1)(0,0,1)[12], seasonal `auto_arima` | 399.5 |
| SARIMAX(1,1,1)(1,0,1)[12] with `Marketing_Spend`, seasonal `auto_arima` | 350.0 |

Hold-out test, training on the first 30 months and forecasting the last 6:

| Model | RMSE (units) |
| --- | --- |
| ARIMA, `auto_arima` search capped at (1,1,2) | 142.05 |
| SARIMAX with `Marketing_Spend`, search capped at (2,1,0) | 122.55 |
| Random Forest with `Marketing_Spend`, `Sales_Lag1`, `Sales_Lag2` | 159.28 |

![Shampoo sales: training data, actual test values, and the ARIMA and SARIMAX forecasts](images/sales-arima-vs-sarimax.png)

The Random Forest relies almost entirely on marketing spend, which accounts for about 96% of its feature importance.

![Random Forest feature importance: Marketing_Spend dominates Sales_Lag1 and Sales_Lag2](images/sales-feature-importance.png)

### Caveats

- `Marketing_Spend` is made-up data, and several cells define a different version of it. The models that use it are therefore not compared on identical inputs, so read the RMSE table as an illustration of the method rather than a ranking.
- The SARIMAX hold-out test and the final 12-month forecast cap the search at a non-seasonal (2,1,0), which is what `auto_arima` selected in an earlier run. With the library versions listed under Requirements, the full search selects the seasonal model shown in the AIC table instead.
- The recursive Random Forest forecast is flat at about 431 units for all 12 months. The planned future spend is higher than any value in the training rows, and tree-based models cannot extrapolate beyond the range they were trained on.
- With only 36 observations and a 6-month test set, all of these scores are noisy.

## Key takeaways

- **Make the series stationary first.** Stabilise the variance with a log transform, remove the trend by differencing, and confirm with the ADF test (p ≤ 0.05).
- **Read `p` from the PACF plot and `q` from the ACF plot**, with `d` equal to the number of differencing rounds needed.
- **`auto_arima` is a starting point.** It minimises AIC, which measures in-sample fit. Always check the result on held-out data.
- **Check the residuals.** A healthy model leaves errors that look like white noise: centred on zero, roughly normal, and with no significant autocorrelation.
- **An exogenous variable can help a lot, but you need its future values** to forecast with it.
- **Undo your transformations.** A model trained on logged data forecasts logged values. Apply `np.exp()` to get back to the original scale.
- **Tree-based models do not extrapolate a trend**, which makes them a poor fit for a growing series unless the trend is removed first.

## Getting started

```bash
git clone https://github.com/Navamanidhassan/Arima-analysis-learn.git
cd Arima-analysis-learn

python -m venv .venv

# Activate the environment with ONE of these:
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS and Linux

pip install -r requirements.txt
pip install notebook
jupyter notebook
```

`requirements.txt` lists the analysis libraries only. To open the notebooks you also need Jupyter (`notebook` or `jupyterlab`), or VS Code with the Jupyter extension and `ipykernel`.

Run the web traffic notebook from the repository root so that it can find `website_data.csv`. The monthly sales notebook needs no data file. It has a `!pip install` cell near the top, which you can skip once the requirements are installed.

### Requirements

- Python 3.10 or later
- `pandas`, `numpy`, `matplotlib`, `statsmodels`, `pmdarima`, `scikit-learn`, `nbformat`
- `scikit-learn` 1.4 or later, because the monthly sales notebook uses `root_mean_squared_error`.

The results in this README come from Python 3.13 with pandas 3.1, statsmodels 0.15, pmdarima 2.1 and scikit-learn 1.9. Other versions can give slightly different `auto_arima` selections and scores.

## Repository structure

```
.
├── Web traffic Timeseries.ipynb                    # Manual ARIMA workflow on website traffic
├── Monthly sales Timeseries_generated_data.ipynb   # ARIMA, SARIMA, SARIMAX and Random Forest on monthly sales
├── website_data.csv                                # Traffic series used by the first notebook
├── images/                                         # Plots used in this README
├── requirements.txt
└── Readme.md
```

## Ideas for next steps

- Time series cross-validation instead of a single train and test split
- A seasonal model for the web traffic series
- Forecasts converted back to the original scale, with errors reported in real units
- One fixed `Marketing_Spend` series across all models, so that the comparison is like for like

## Acknowledgements

- The web traffic notebook and `website_data.csv` follow the tutorial [How to build ARIMA models in Python for time series forecasting](https://youtu.be/-aCF0_wfVwY) by Just into Data ([source code](https://github.com/liannewriting/YouTube-videos-public/tree/main/arima-model-time-series-prediction-python)).
- The shampoo sales series is a well-known teaching dataset, originally from Makridakis, Wheelwright and Hyndman (1998).
