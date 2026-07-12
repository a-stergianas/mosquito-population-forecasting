"""Train, evaluate, and plot the four neural-network experiments in the thesis."""

import argparse
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from neural_network import MosquitoDataset, NeuralNet


ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = ROOT / "data"
RESULTS_DIRECTORY = ROOT / "results"

learning_rate = 0.001
batch_size = 256
random_seed = 1

experiments = {
    "baseline": {
        "dataset": "culex_imputed_current_day_features.csv",
        "epochs": 20,
        "plot_name": "baseline_current_day",
    },
    "approach_1": {
        "dataset": "culex_current_and_28_daily_lags.csv",
        "epochs": 20,
        "plot_name": "approach_1_daily_lags",
    },
    "approach_2": {
        "dataset": "culex_28_daily_lags_and_summary_features.csv",
        "epochs": 20,
        "plot_name": "approach_2_lags_and_summaries",
    },
    "approach_3": {
        "dataset": "culex_current_and_28_day_summary_features.csv",
        "epochs": 40,
        "plot_name": "approach_3_summaries_only",
    },
}


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        choices=["all", *experiments],
        default="all",
        help="Experiment to run. The default runs all four.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Optional epoch override, useful for a quick smoke test.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    return parser.parse_args()


def select_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(device_name)


def set_random_seed():
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)


def load_data(dataset_path):
    data = pd.read_csv(dataset_path, low_memory=False)
    data = data.dropna().reset_index(drop=True)

    feature_columns = [
        column for column in data.columns
        if column not in {"dt_placement", "target"}
    ]
    X = data[feature_columns].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(data["target"], errors="raise")

    train_X, validation_X, train_y, validation_y = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_seed,
    )

    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_X)
    validation_X = scaler.transform(validation_X)

    return (
        train_X,
        validation_X,
        train_y.to_numpy(),
        validation_y.to_numpy(),
        scaler,
        feature_columns,
    )


def calculate_epoch_metrics(model, data_loader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_observations = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for X, y in data_loader:
            X = X.to(device)
            y = y.to(device)

            if is_training:
                optimizer.zero_grad()

            predictions = model(X).squeeze(1)
            loss = criterion(predictions, y)

            if is_training:
                loss.backward()
                optimizer.step()

            number_of_observations = len(y)
            total_squared_error += loss.item() * number_of_observations
            total_absolute_error += mean_absolute_error(
                y.detach().cpu().numpy(),
                predictions.detach().cpu().numpy(),
            ) * number_of_observations
            total_observations += number_of_observations

    return (
        total_squared_error / total_observations,
        total_absolute_error / total_observations,
    )


def save_plot(history, metric, output_path, maximum_epoch=None):
    plot_data = history if maximum_epoch is None else history.iloc[:maximum_epoch]

    plt.figure(figsize=(6.4, 4.8))
    plt.plot(plot_data["epoch"], plot_data[f"{metric}_train"], label="Train")
    plt.plot(
        plot_data["epoch"],
        plot_data[f"{metric}_validation"],
        label="Validation",
    )
    plt.xlabel("Epoch")
    plt.ylabel(f"{metric.upper()} {'Loss' if metric == 'mse' else 'Accuracy'}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=100)
    plt.close()


def save_experiment_plots(experiment_name, plot_name, history, plot_directory):
    plot_directory.mkdir(parents=True, exist_ok=True)

    if experiment_name == "approach_3" and len(history) >= 20:
        save_plot(history, "mse", plot_directory / f"{plot_name}_mse_epochs_1_20.png", 20)
        save_plot(history, "mae", plot_directory / f"{plot_name}_mae_epochs_1_20.png", 20)
        save_plot(history, "mse", plot_directory / f"{plot_name}_mse_epochs_1_40.png")
        save_plot(history, "mae", plot_directory / f"{plot_name}_mae_epochs_1_40.png")
    else:
        save_plot(history, "mse", plot_directory / f"{plot_name}_mse.png")
        save_plot(history, "mae", plot_directory / f"{plot_name}_mae.png")


def run_experiment(experiment_name, configuration, device, epoch_override=None):
    dataset_path = DATA_DIRECTORY / configuration["dataset"]
    number_of_epochs = epoch_override or configuration["epochs"]

    train_X, validation_X, train_y, validation_y, scaler, feature_columns = load_data(
        dataset_path
    )
    train_dataset = MosquitoDataset(train_X, train_y)
    validation_dataset = MosquitoDataset(validation_X, validation_y)

    generator = torch.Generator().manual_seed(random_seed)
    training_generator = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_generator = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    model = NeuralNet(len(feature_columns)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = []
    best_validation_mae = float("inf")
    best_epoch = 0
    experiment_directory = RESULTS_DIRECTORY / "models" / experiment_name
    experiment_directory.mkdir(parents=True, exist_ok=True)

    print(f"\n{experiment_name}: {len(feature_columns)} features, {number_of_epochs} epochs")
    print("Epoch | MSE Train | MSE Val | MAE Train | MAE Val")

    for epoch in range(number_of_epochs):
        mse_train, mae_train = calculate_epoch_metrics(
            model, training_generator, criterion, device, optimizer
        )
        mse_validation, mae_validation = calculate_epoch_metrics(
            model, validation_generator, criterion, device
        )

        history.append({
            "epoch": epoch + 1,
            "mse_train": mse_train,
            "mse_validation": mse_validation,
            "mae_train": mae_train,
            "mae_validation": mae_validation,
        })

        print(
            f"{epoch + 1:>5} | {mse_train:>9.4f} | {mse_validation:>7.4f} | "
            f"{mae_train:>9.4f} | {mae_validation:>7.4f}"
        )

        if mae_validation < best_validation_mae:
            best_validation_mae = mae_validation
            best_epoch = epoch + 1
            torch.save(model.state_dict(), experiment_directory / "best_model.pt")

    history = pd.DataFrame(history)
    history.to_csv(experiment_directory / "training_history.csv", index=False)
    joblib.dump(scaler, experiment_directory / "scaler.joblib")
    (experiment_directory / "feature_columns.txt").write_text(
        "\n".join(feature_columns), encoding="utf-8"
    )
    save_experiment_plots(
        experiment_name,
        configuration["plot_name"],
        history,
        RESULTS_DIRECTORY / "reproduced_plots",
    )

    best_result = history.loc[history["epoch"] == best_epoch].iloc[0]
    return {
        "experiment": experiment_name,
        "dataset": configuration["dataset"],
        "features": len(feature_columns),
        "best_epoch": best_epoch,
        "mse_train": best_result["mse_train"],
        "mse_validation": best_result["mse_validation"],
        "mae_train": best_result["mae_train"],
        "mae_validation": best_result["mae_validation"],
    }


if __name__ == "__main__":
    arguments = parse_arguments()
    device = select_device(arguments.device)
    selected_experiments = experiments if arguments.experiment == "all" else {
        arguments.experiment: experiments[arguments.experiment]
    }

    set_random_seed()
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    results = []

    print(f"Using device: {device}")
    for name, configuration in selected_experiments.items():
        results.append(run_experiment(name, configuration, device, arguments.epochs))

    new_results = pd.DataFrame(results)
    metrics_path = RESULTS_DIRECTORY / "reproduced_metrics.csv"
    if metrics_path.exists() and arguments.experiment != "all":
        old_results = pd.read_csv(metrics_path)
        old_results = old_results[
            ~old_results["experiment"].isin(new_results["experiment"])
        ]
        new_results = pd.concat([old_results, new_results], ignore_index=True)
    new_results.to_csv(metrics_path, index=False)

    print(f"\nSaved metrics to {metrics_path}")
