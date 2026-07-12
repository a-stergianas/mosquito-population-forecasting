"""Run the exploratory RNN, LSTM, and GRU experiments."""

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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "culex_single_observation_per_date.csv"
RESULTS_DIRECTORY = ROOT / "results" / "exploratory" / "recurrent"

learning_rate = 0.001
batch_size = 64
random_seed = 1


class MosquitoSequenceDataset(Dataset):

    def __init__(self, X, y, sequence_length):
        sequences = []
        targets = []

        for index in range(sequence_length - 1, len(X)):
            start = index - sequence_length + 1
            sequences.append(X[start:index + 1])
            targets.append(y[index])

        self.X = torch.tensor(np.asarray(sequences), dtype=torch.float)
        self.y = torch.tensor(np.asarray(targets), dtype=torch.float)

    def __getitem__(self, index):
        return self.X[index], self.y[index]

    def __len__(self):
        return len(self.X)


class RecurrentNet(nn.Module):

    def __init__(self, model_type, input_size, hidden_size, num_layers):
        super(RecurrentNet, self).__init__()
        recurrent_classes = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU,
        }
        recurrent_class = recurrent_classes[model_type]
        self.recurrent = recurrent_class(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0,
        )
        self.layer_out = nn.Linear(hidden_size, 1)

    def forward(self, x):
        output, _ = self.recurrent(x)
        return self.layer_out(output[:, -1, :]).squeeze(1)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", "rnn", "lstm", "gru"], default="all")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--sequence-length", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=10)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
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


def load_sequence_data(sequence_length):
    data = pd.read_csv(DATA_PATH)
    data["dt_placement"] = pd.to_datetime(data["dt_placement"])
    data = data.dropna().sort_values("dt_placement").reset_index(drop=True)

    feature_columns = [
        column for column in data.columns
        if column not in {"dt_placement", "target"}
    ]
    split_index = int(len(data) * 0.8)
    train_data = data.iloc[:split_index]
    validation_data = data.iloc[split_index:]

    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_data[feature_columns])
    validation_X = scaler.transform(validation_data[feature_columns])

    training_dataset = MosquitoSequenceDataset(
        train_X,
        train_data["target"].to_numpy(),
        sequence_length,
    )
    validation_dataset = MosquitoSequenceDataset(
        validation_X,
        validation_data["target"].to_numpy(),
        sequence_length,
    )
    return training_dataset, validation_dataset, scaler, feature_columns


def calculate_metrics(model, data_loader, criterion, device, optimizer=None):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    observations = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for X, y in data_loader:
            X = X.to(device)
            y = y.to(device)
            if is_training:
                optimizer.zero_grad()

            predictions = model(X)
            loss = criterion(predictions, y)
            if is_training:
                loss.backward()
                optimizer.step()

            current_observations = len(y)
            squared_error += loss.item() * current_observations
            absolute_error += mean_absolute_error(
                y.detach().cpu().numpy(),
                predictions.detach().cpu().numpy(),
            ) * current_observations
            observations += current_observations

    return squared_error / observations, absolute_error / observations


def save_plots(history, model_type, output_directory):
    for metric in ["mse", "mae"]:
        plt.figure(figsize=(6.4, 4.8))
        plt.plot(history["epoch"], history[f"{metric}_train"], label="Train")
        plt.plot(history["epoch"], history[f"{metric}_validation"], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(metric.upper())
        plt.title(f"{model_type.upper()} {metric.upper()}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_directory / f"{model_type}_{metric}.png", dpi=100)
        plt.close()


def run_model(model_type, arguments, device):
    training_dataset, validation_dataset, scaler, feature_columns = load_sequence_data(
        arguments.sequence_length
    )
    training_generator = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=False,
    )
    validation_generator = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    model = RecurrentNet(
        model_type,
        len(feature_columns),
        arguments.hidden_size,
        arguments.num_layers,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    output_directory = RESULTS_DIRECTORY / model_type
    output_directory.mkdir(parents=True, exist_ok=True)
    history = []
    best_mae = float("inf")
    best_epoch = 0

    print(f"\n{model_type.upper()} | sequence length {arguments.sequence_length}")
    print("Epoch | MSE Train | MSE Val | MAE Train | MAE Val")

    for epoch in range(arguments.epochs):
        mse_train, mae_train = calculate_metrics(
            model, training_generator, criterion, device, optimizer
        )
        mse_validation, mae_validation = calculate_metrics(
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

        if mae_validation < best_mae:
            best_mae = mae_validation
            best_epoch = epoch + 1
            torch.save(model.state_dict(), output_directory / "best_model.pt")

    history = pd.DataFrame(history)
    history.to_csv(output_directory / "training_history.csv", index=False)
    joblib.dump(scaler, output_directory / "scaler.joblib")
    (output_directory / "feature_columns.txt").write_text(
        "\n".join(feature_columns), encoding="utf-8"
    )
    save_plots(history, model_type, output_directory)

    best_result = history.loc[history["epoch"] == best_epoch].iloc[0]
    return {
        "model": model_type,
        "sequence_length": arguments.sequence_length,
        "features": len(feature_columns),
        "best_epoch": best_epoch,
        "mse_validation": best_result["mse_validation"],
        "mae_validation": best_result["mae_validation"],
    }


if __name__ == "__main__":
    arguments = parse_arguments()
    if arguments.sequence_length < 1:
        raise ValueError("--sequence-length must be at least 1")

    set_random_seed()
    device = select_device(arguments.device)
    selected_models = ["rnn", "lstm", "gru"] if arguments.model == "all" else [arguments.model]
    print(f"Using device: {device}")

    results = [run_model(model_type, arguments, device) for model_type in selected_models]
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(RESULTS_DIRECTORY / "metrics.csv", index=False)
