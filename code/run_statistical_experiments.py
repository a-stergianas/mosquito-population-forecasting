"""Run exploratory ARIMA, SARIMA, ARIMAX, and SARIMAX experiments."""

import argparse
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "culex_single_observation_per_date.csv"
RESULTS_DIRECTORY = ROOT / "results" / "exploratory" / "statistical"

model_settings = {
    "arima": {
        "order": (1, 0, 1),
        "seasonal_order": None,
        "use_exogenous_features": False,
    },
    "sarima": {
        "order": (1, 0, 1),
        "seasonal_order": (1, 0, 1, 10),
        "use_exogenous_features": False,
    },
    "arimax": {
        "order": (20, 0, 1),
        "seasonal_order": None,
        "use_exogenous_features": True,
    },
    "sarimax": {
        "order": (1, 0, 0),
        "seasonal_order": (1, 0, 1, 10),
        "use_exogenous_features": True,
    },
}


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["all", *model_settings],
        default="all",
    )
    parser.add_argument(
        "--maximum-iterations",
        type=int,
        default=200,
        help="Maximum optimizer iterations for each fitted model.",
    )
    return parser.parse_args()


def load_data():
    data = pd.read_csv(DATA_PATH)
    data["dt_placement"] = pd.to_datetime(data["dt_placement"])
    data = data.dropna().sort_values("dt_placement").reset_index(drop=True)

    feature_columns = [
        column for column in data.columns
        if column not in {"dt_placement", "target"}
    ]
    split_index = int(len(data) * 0.8)
    training_data = data.iloc[:split_index].copy()
    validation_data = data.iloc[split_index:].copy()

    scaler = StandardScaler()
    training_features = scaler.fit_transform(training_data[feature_columns])
    validation_features = scaler.transform(validation_data[feature_columns])
    training_features = pd.DataFrame(training_features, columns=feature_columns)
    validation_features = pd.DataFrame(validation_features, columns=feature_columns)

    return training_data, validation_data, training_features, validation_features, scaler


def create_model(settings, target, exogenous_features):
    if settings["seasonal_order"] is None:
        return ARIMA(
            target,
            exog=exogenous_features,
            order=settings["order"],
        )

    return SARIMAX(
        target,
        exog=exogenous_features,
        order=settings["order"],
        seasonal_order=settings["seasonal_order"],
        enforce_stationarity=False,
        enforce_invertibility=False,
    )


def save_forecast_plot(model_name, dates, actual, predicted, output_path):
    plt.figure(figsize=(10, 5))
    plt.plot(dates, actual, marker="o", label="Actual")
    plt.plot(dates, predicted, marker="o", label="Forecast")
    plt.xlabel("Observation date")
    plt.ylabel("Mosquito target")
    plt.title(f"{model_name.upper()} forecast")
    plt.xticks(rotation=30, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close()


def run_model(
    model_name,
    settings,
    training_data,
    validation_data,
    training_features,
    validation_features,
    scaler,
    maximum_iterations,
):
    output_directory = RESULTS_DIRECTORY / model_name
    output_directory.mkdir(parents=True, exist_ok=True)

    if settings["use_exogenous_features"]:
        exogenous_train = training_features
        exogenous_validation = validation_features
        joblib.dump(scaler, output_directory / "scaler.joblib")
    else:
        exogenous_train = None
        exogenous_validation = None

    model = create_model(settings, training_data["target"], exogenous_train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted_model = model.fit(method_kwargs={"maxiter": maximum_iterations})

    predictions = fitted_model.forecast(
        steps=len(validation_data),
        exog=exogenous_validation,
    )
    predictions = np.asarray(predictions)
    actual = validation_data["target"].to_numpy()
    mae = mean_absolute_error(actual, predictions)
    mse = mean_squared_error(actual, predictions)

    prediction_data = pd.DataFrame({
        "dt_placement": validation_data["dt_placement"].dt.strftime("%Y-%m-%d"),
        "actual": actual,
        "predicted": predictions,
        "error": predictions - actual,
    })
    prediction_data.to_csv(output_directory / "predictions.csv", index=False)
    fitted_model.save(output_directory / "fitted_model.pkl")
    save_forecast_plot(
        model_name,
        validation_data["dt_placement"],
        actual,
        predictions,
        output_directory / "forecast.png",
    )

    print(f"{model_name.upper()}: MSE {mse:.4f}, MAE {mae:.4f}")
    return {
        "model": model_name,
        "order": str(settings["order"]),
        "seasonal_order": str(settings["seasonal_order"]),
        "exogenous_features": settings["use_exogenous_features"],
        "mse_validation": mse,
        "mae_validation": mae,
    }


if __name__ == "__main__":
    arguments = parse_arguments()
    if arguments.maximum_iterations < 1:
        raise ValueError("--maximum-iterations must be at least 1")

    loaded_data = load_data()
    selected_models = model_settings if arguments.model == "all" else {
        arguments.model: model_settings[arguments.model]
    }
    results = []

    for name, settings in selected_models.items():
        results.append(
            run_model(
                name,
                settings,
                *loaded_data,
                arguments.maximum_iterations,
            )
        )

    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(RESULTS_DIRECTORY / "metrics.csv", index=False)
