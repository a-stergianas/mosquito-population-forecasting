# Mosquito Population Forecasting

Code, datasets, and results accompanying the bachelor's thesis **"Mosquito Population Forecasting Using Machine Learning and Time Series Methods"** by Achilleas Stergianas, Aristotle University of Thessaloniki, 2023.

- [Official AUTH thesis record](https://ikee.lib.auth.gr/record/352385/?ln=el)
- [Thesis PDF](thesis.pdf)

The study predicts _Culex_ mosquito abundance on a 0-9 scale using environmental, meteorological, temporal, geographic, and remotely sensed variables. The final comparison uses feed-forward neural networks with different representations of the preceding 28 days.

## Repository structure

```text
mosquito-population-forecasting/
|-- thesis.pdf
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- data/
|-- code/
|   |-- prepare_datasets.py
|   |-- neural_network.py
|   |-- run_experiments.py
|   |-- run_recurrent_experiments.py
|   `-- run_statistical_experiments.py
`-- results/plots/
```

## Datasets

The main modeling files contain the same 7,101 station-date observations from 163 locations and 657 dates. Each successive dataset changes only the feature representation.

| File                                            |    Rows | Columns | Purpose / difference                                                                                    |
| ----------------------------------------------- | ------: | ------: | ------------------------------------------------------------------------------------------------------- |
| `culex_original_unprocessed.csv`                |   7,101 |      50 | Original observations before missing-value processing and time encoding.                                |
| `culex_imputed_current_day_features.csv`        |   7,101 |      49 | Station-based missing-value filling plus cyclical day/month features. Used by the baseline.             |
| `environmental_history_previous_28_days.csv`    | 109,949 |      33 | Daily environmental lookup table used to construct lag and summary features; it has no mosquito target. |
| `culex_current_and_28_daily_lags.csv`           |   7,101 |     473 | Baseline features plus 15 measurements for each previous day (420 lag columns). Approach 1.             |
| `culex_28_daily_lags_and_summary_features.csv`  |   7,101 |     486 | Approach 1 plus 13 monthly-index and recent-LST summaries. Approach 2.                                  |
| `culex_current_and_28_day_summary_features.csv` |   7,101 |      50 | Current-day features plus summaries, without the 420 lag columns. Approach 3 and best model.            |
| `culex_single_observation_per_date.csv`         |     657 |      50 | One retained station observation per date for exploratory recurrent and statistical models.             |

## Thesis experiments and plots

MSE penalizes large errors more strongly, while MAE is the average absolute difference between predicted and observed values. Lower is better. Each pair shows training and validation performance for the same experiment.

### Baseline - current-day features

<table>
  <tr><th>MSE - Figure 6.1</th><th>MAE - Figure 6.2</th></tr>
  <tr>
    <td><img src="results/plots/baseline_current_day_mse.png" alt="Baseline MSE"></td>
    <td><img src="results/plots/baseline_current_day_mae.png" alt="Baseline MAE"></td>
  </tr>
</table>

Uses approximately 47 current-day predictors. Best validation MAE: **1.4542** at epoch 14.

### Approach 1 - current day plus 28 individual daily lags

<table>
  <tr><th>MSE - Figure 6.3</th><th>MAE - Figure 6.4</th></tr>
  <tr>
    <td><img src="results/plots/approach_1_daily_lags_mse.png" alt="Approach 1 MSE"></td>
    <td><img src="results/plots/approach_1_daily_lags_mae.png" alt="Approach 1 MAE"></td>
  </tr>
</table>

Uses 471 predictors, including all individual lag values. Best validation MAE: **1.4673** at epoch 19.

### Approach 2 - daily lags plus summary features

<table>
  <tr><th>MSE - Figure 6.5</th><th>MAE - Figure 6.6</th></tr>
  <tr>
    <td><img src="results/plots/approach_2_lags_and_summaries_mse.png" alt="Approach 2 MSE"></td>
    <td><img src="results/plots/approach_2_lags_and_summaries_mae.png" alt="Approach 2 MAE"></td>
  </tr>
</table>

Adds 13 recent-history summaries to the lag representation. Best validation MAE: **1.4747** at epoch 15.

### Approach 3 - current day plus summary history

<table>
  <tr><th>MSE, epochs 1-20 - Figure 6.7</th><th>MAE, epochs 1-20 - Figure 6.8</th></tr>
  <tr>
    <td><img src="results/plots/approach_3_summaries_only_mse_epochs_1_20.png" alt="Approach 3 MSE, epochs 1 to 20"></td>
    <td><img src="results/plots/approach_3_summaries_only_mae_epochs_1_20.png" alt="Approach 3 MAE, epochs 1 to 20"></td>
  </tr>
</table>

Validation MAE reached **1.3755** at epoch 20, so training was extended to 40 epochs.

<table>
  <tr><th>MSE, epochs 1-40 - Figure 6.9</th><th>MAE, epochs 1-40 - Figure 6.10</th></tr>
  <tr>
    <td><img src="results/plots/approach_3_summaries_only_mse_epochs_1_40.png" alt="Approach 3 MSE, epochs 1 to 40"></td>
    <td><img src="results/plots/approach_3_summaries_only_mae_epochs_1_40.png" alt="Approach 3 MAE, epochs 1 to 40"></td>
  </tr>
</table>

Best validation MAE: **1.3485** at epoch 30.

### Results summary

| Experiment | Dataset representation        | Predictors | Best epoch | Validation MSE | Validation MAE |
| ---------- | ----------------------------- | ---------: | ---------: | -------------: | -------------: |
| Baseline   | Current-day features          |        ~47 |         14 |         3.5190 |         1.4542 |
| Approach 1 | Current day + 28 daily lags   |        471 |         19 |         3.3819 |         1.4673 |
| Approach 2 | Daily lags + summaries        |        484 |         15 |         3.4599 |         1.4747 |
| Approach 3 | Current day + summary history |         48 |         30 |     **3.0751** |     **1.3485** |

## Reproduce the thesis experiments

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt

python code/prepare_datasets.py
python code/run_experiments.py
```

Dataset preparation writes regenerated files to `data/generated/`, leaving the published datasets unchanged. Training outputs are written to:

- `results/models/<experiment>/best_model.pt`
- `results/models/<experiment>/scaler.joblib`
- `results/models/<experiment>/training_history.csv`
- `results/reproduced_metrics.csv`
- `results/reproduced_plots/`

Run one experiment:

```bash
python code/run_experiments.py --experiment approach_3
```

Run a quick code check:

```bash
python code/run_experiments.py --experiment baseline --epochs 1 --device cpu
```

Default settings match the thesis scripts: random seed 1, 80/20 split, `StandardScaler`, batch size 256, learning rate 0.001, Adam optimizer, MSE loss, 30% dropout, and MAE evaluation.

## Exploratory time-series models

Chapter 5 examines RNN, LSTM, GRU, ARIMA, SARIMA, ARIMAX, and SARIMAX. The thesis did not use them in the final comparison because observations come from different locations at irregular intervals, so they do not form one continuous location-specific time series.

```bash
# RNN, LSTM, and GRU
python code/run_recurrent_experiments.py
python code/run_recurrent_experiments.py --model lstm

# ARIMA, SARIMA, ARIMAX, and SARIMAX
python code/run_statistical_experiments.py
python code/run_statistical_experiments.py --model sarima
```

Generated exploratory outputs are stored in `results/exploratory/` and ignored by Git.

## Citation

```bibtex
@thesis{stergianas2023mosquito,
  author      = {Stergianas, Achilleas},
  title       = {Mosquito Population Forecasting Using Machine Learning and Time Series Methods},
  type        = {Bachelor's thesis},
  institution = {Aristotle University of Thessaloniki},
  year        = {2023},
  month       = sep,
  url         = {https://ikee.lib.auth.gr/record/352385/}
}
```

Official record: [Aristotle University of Thessaloniki Institutional Repository](https://ikee.lib.auth.gr/record/352385/?ln=el).
