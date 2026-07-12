"""Recreate the feature sets used by the four thesis experiments."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = ROOT / "data"

lag_features = [
    "ndvi", "ndwi", "ndmi", "ndbi",
    "ndvi_mean", "ndvi_std", "ndwi_mean", "ndwi_std",
    "ndmi_mean", "ndmi_std", "ndbi_mean", "ndbi_std",
    "lst_day", "lst_night", "lst_average",
]

summary_source_features = [
    "ndvi_mean", "ndwi_mean", "ndmi_mean", "ndbi_mean",
    "ndvi_std", "ndwi_std", "ndmi_std", "ndbi_std",
]

compact_feature_columns = [
    "dt_placement", "x", "y", "ndvi", "ndwi", "ndmi", "ndbi",
    "ndvi_mean", "ndvi_std", "ndwi_mean", "ndwi_std",
    "ndmi_mean", "ndmi_std", "ndbi_mean", "ndbi_std",
    "lst_average", "acc_rainfall_1week", "acc_rainfall_2week",
    "acc_rainfall_3week", "acc_rainfall_4week", "acc_rainfall_jan",
    "DISTANCE_TO_COAST", "DISTANCE_TO_RIVER", "SLOPE_mean_1km",
    "ASPECT_mean_200m", "ELEVATION_mean_1km", "HILLSHADE_mean_1km",
    "FS_AREA_1km", "FLOW_ACCU_200m", "landcover", "day_sin", "day_cos",
    "mo_sin", "mo_cos", "lst_over30_days_month", "lst_over20_days_month",
    "ndvi_mean_month_median", "ndwi_mean_month_median",
    "ndmi_mean_month_median", "ndbi_mean_month_median",
    "ndvi_std_month_median", "ndwi_std_month_median",
    "ndmi_std_month_median", "ndbi_std_month_median",
    "lst_28_days_mean", "lst_14_days_mean", "lst_7_days_mean",
    "lst_3_days_mean", "lst_14_days_std", "target",
]


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DATA_DIRECTORY / "generated",
        help="Generated files are kept separate from the published thesis datasets.",
    )
    return parser.parse_args()


def fill_missing_values(data):
    data = data.copy()
    data["dt_placement"] = pd.to_datetime(data["dt_placement"])
    data = data.sort_values(["x", "dt_placement"]).reset_index(drop=True)

    excluded_columns = {"dt_placement", "x", "y"}
    value_columns = [column for column in data.columns if column not in excluded_columns]

    # The original thesis code grouped stations by x and filled with the station mean.
    for column in value_columns:
        data[column] = data[column].fillna(
            data.groupby("x")[column].transform("mean")
        )
        data[column] = data.groupby("x")[column].ffill()
        data[column] = data.groupby("x")[column].bfill()

    data["day_sin"] = np.sin(data["days_distance"] * (2 * np.pi / 365))
    data["day_cos"] = np.cos(data["days_distance"] * (2 * np.pi / 365))
    data = data.drop(
        columns=["null_island_distance", "vert_distance", "days_distance"],
        errors="ignore",
    )
    return data


def prepare_environmental_history(history):
    history = history.copy()
    history["dt_placement"] = pd.to_datetime(history["dt_placement"])

    average_columns = {
        "lst_jan_average": ("lst_jan_day_mean", "lst_jan_night_mean"),
        "lst_feb_average": ("lst_feb_day_mean", "lst_feb_night_mean"),
        "lst_mar_average": ("lst_mar_day_mean", "lst_mar_night_mean"),
        "lst_apr_average": ("lst_apr_day_mean", "lst_apr_night_mean"),
    }
    for output_column, (day_column, night_column) in average_columns.items():
        if output_column not in history:
            history[output_column] = (
                history[day_column] + history[night_column]
            ) / 2

    return history.sort_values(["x", "y", "dt_placement"])


def add_previous_day_features(current_data, history):
    data = current_data.drop(
        columns=["summer_days_year", "summer_days_month"],
        errors="ignore",
    ).copy()
    history_index = history.set_index(["x", "y", "dt_placement"])
    new_columns = {}

    for number_of_days in range(1, 29):
        lookup_index = pd.MultiIndex.from_arrays(
            [
                data["x"],
                data["y"],
                data["dt_placement"] - pd.Timedelta(days=number_of_days),
            ],
            names=["x", "y", "dt_placement"],
        )
        previous_values = history_index.reindex(lookup_index)
        previous_values.index = data.index

        for feature in lag_features:
            new_columns[f"{feature}_prev_{number_of_days}"] = previous_values[feature]

        if number_of_days == 14:
            new_columns["acc_rainfall_3week"] = (
                data["acc_rainfall_2week"]
                + previous_values["acc_rainfall_1week"]
            )
            new_columns["acc_rainfall_4week"] = (
                data["acc_rainfall_2week"]
                + previous_values["acc_rainfall_2week"]
            )

    return pd.concat([data, pd.DataFrame(new_columns, index=data.index)], axis=1)


def add_warm_day_features(data):
    data = data.copy()
    previous_lsts = data[
        [f"lst_average_prev_{number}" for number in range(1, 29)]
    ]
    data["lst_over30_days_month"] = (previous_lsts > 30).sum(axis=1)
    data["lst_over20_days_month"] = (previous_lsts > 20).sum(axis=1)

    # Year-to-date counts use the observation rows available for each station.
    ordered = data.sort_values(["x", "y", "dt_placement"])
    years = ordered["dt_placement"].dt.year
    ordered["lst_over30_days_year"] = (
        (ordered["lst_average"] > 30).groupby([ordered["x"], ordered["y"], years]).cumsum()
    )
    ordered["lst_over20_days_year"] = (
        (ordered["lst_average"] > 20).groupby([ordered["x"], ordered["y"], years]).cumsum()
    )
    return ordered.sort_index()


def add_summary_features(data):
    data = data.copy()

    for feature in summary_source_features:
        previous_columns = [f"{feature}_prev_{number}" for number in range(1, 29)]
        data[f"{feature}_month_median"] = data[previous_columns + [feature]].median(axis=1)

    lst_columns = [f"lst_average_prev_{number}" for number in range(1, 29)]
    data["lst_28_days_mean"] = data[lst_columns].mean(axis=1)
    data["lst_14_days_mean"] = data[lst_columns[:14]].mean(axis=1)
    data["lst_7_days_mean"] = data[lst_columns[:7]].mean(axis=1)
    data["lst_3_days_mean"] = data[lst_columns[:3]].mean(axis=1)
    data["lst_14_days_std"] = data[lst_columns[:14]].std(axis=1).fillna(0)

    return data


def save_dataset(data, output_path):
    data = data.copy()
    data["dt_placement"] = data["dt_placement"].dt.strftime("%Y-%m-%d")
    data.to_csv(output_path, index=False)
    print(f"Saved {len(data)} rows and {len(data.columns)} columns to {output_path}")


if __name__ == "__main__":
    arguments = parse_arguments()
    arguments.output_directory.mkdir(parents=True, exist_ok=True)

    original_data = pd.read_csv(DATA_DIRECTORY / "culex_original_unprocessed.csv")
    environmental_history = pd.read_csv(
        DATA_DIRECTORY / "environmental_history_previous_28_days.csv",
        low_memory=False,
    )

    baseline_data = fill_missing_values(original_data)
    environmental_history = prepare_environmental_history(environmental_history)
    daily_lag_data = add_previous_day_features(baseline_data, environmental_history)
    daily_lag_data = add_warm_day_features(daily_lag_data)
    lag_and_summary_data = add_summary_features(daily_lag_data)
    summary_data = lag_and_summary_data[compact_feature_columns]

    save_dataset(
        baseline_data,
        arguments.output_directory / "culex_imputed_current_day_features.csv",
    )
    save_dataset(
        daily_lag_data,
        arguments.output_directory / "culex_current_and_28_daily_lags.csv",
    )
    save_dataset(
        lag_and_summary_data,
        arguments.output_directory / "culex_28_daily_lags_and_summary_features.csv",
    )
    save_dataset(
        summary_data,
        arguments.output_directory / "culex_current_and_28_day_summary_features.csv",
    )

