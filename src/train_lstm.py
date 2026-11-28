import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

DATA_PATH = "data/processed/idx_composite_clean.csv"
MODEL_PATH = "models/lstm_idx_forecaster.pth"
ASSETS_DIR = "assets"

plt.rcParams["figure.facecolor"] = "#0d1117"
plt.rcParams["axes.facecolor"] = "#161b22"
plt.rcParams["axes.edgecolor"] = "#30363d"
plt.rcParams["axes.labelcolor"] = "#e2e8f0"
plt.rcParams["xtick.color"] = "#94a3b8"
plt.rcParams["ytick.color"] = "#94a3b8"
plt.rcParams["text.color"] = "#f8fafc"


def generate_idx_market_data(n_days=1000):
    np.random.seed(42)
    dates = pd.bdate_range(end="2026-11-27", periods=n_days)

    # Simulasi pergerakan indeks IDX (rentang realistis ~6,800 - 7,900)
    drift = 0.00025
    volatility = 0.0075
    shocks = np.random.normal(drift, volatility, n_days)
    seasonal = 0.0015 * np.sin(np.linspace(0, 18 * np.pi, n_days))
    log_returns = shocks + seasonal

    close_prices = 6850.0 * np.exp(np.cumsum(log_returns))
    volume = np.random.randint(12_000_000_000, 26_000_000_000, size=n_days, dtype=np.int64)

    df = pd.DataFrame({
        "date": dates,
        "close": np.round(close_prices, 2),
        "volume": volume
    })
    df["ma_7"] = df["close"].rolling(window=7).mean().bfill()
    df["ma_21"] = df["close"].rolling(window=21).mean().bfill()
    df["daily_return"] = df["close"].pct_change().fillna(0.0)

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df


def create_sequences(data, seq_length=20):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        xs.append(data[i:(i + seq_length)])
        ys.append(data[i + seq_length, 0])  # Target: kolom 0 (close price)
    return np.array(xs), np.array(ys)


class IDXStockLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


def run_training():
    torch.manual_seed(42)
    os.makedirs("models", exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

    df = generate_idx_market_data()
    features = ["close", "ma_7", "ma_21", "daily_return"]
    raw_values = df[features].values

    # Split Train (80%) & Test (20%) secara kronologis
    split_idx = int(len(raw_values) * 0.8)
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(raw_values[:split_idx])
    test_scaled = scaler.transform(raw_values[split_idx:])

    seq_len = 20
    X_train, y_train = create_sequences(train_scaled, seq_len)
    X_test, y_test = create_sequences(test_scaled, seq_len)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)),
        batch_size=32,
        shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IDXStockLSTM(input_size=len(features)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)

    epochs = 45
    train_losses, val_losses = [], []

    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(device)

    print("=" * 62)
    print(f"🧠 TRAINING PYTORCH LSTM FORECASTER (Device: {device})")
    for epoch in range(1, epochs + 1):
        model.train()
        batch_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            batch_loss += loss.item() * bx.size(0)

        train_loss = batch_loss / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_test_t)
            val_loss = criterion(val_pred, y_test_t).item()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if epoch % 15 == 0 or epoch == 1:
            print(f"   • Epoch [{epoch:02d}/{epochs}] | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}")

    # Simpan model PyTorch
    torch.save(model.state_dict(), MODEL_PATH)

    # Inverse transform ke skala harga asli (poin indeks)
    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_test_t).cpu().numpy()

    dummy_pred = np.zeros((len(preds_scaled), len(features)))
    dummy_pred[:, 0] = preds_scaled[:, 0]
    preds_actual = scaler.inverse_transform(dummy_pred)[:, 0]

    dummy_true = np.zeros((len(y_test), len(features)))
    dummy_true[:, 0] = y_test
    y_true_actual = scaler.inverse_transform(dummy_true)[:, 0]

    rmse = np.sqrt(mean_squared_error(y_true_actual, preds_actual))
    mape = mean_absolute_percentage_error(y_true_actual, preds_actual) * 100

    # Chart 1: Training vs Validation Loss Curve
    fig1, ax1 = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    ax1.plot(range(1, epochs + 1), train_losses, linewidth=2.2, color="#38bdf8", label="Training Loss (MSE)")
    ax1.plot(range(1, epochs + 1), val_losses, linewidth=2.2, color="#f97316", label="Validation Loss (MSE)")
    ax1.set_title("PyTorch LSTM Learning Curve (MSE Loss)", fontsize=13, fontweight="bold", color="#38bdf8")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean Squared Error")
    ax1.legend(facecolor="#0d1117", edgecolor="#30363d")
    ax1.grid(True, linestyle="--", alpha=0.2)
    sns.despine()
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/01_lstm_learning_curve.png", dpi=300)
    plt.close()

    # Chart 2: Actual vs Predicted IDX Index
    test_dates = df["date"].iloc[split_idx + seq_len:].values
    fig2, ax2 = plt.subplots(figsize=(10, 5.2), dpi=300)
    ax2.plot(test_dates, y_true_actual, linewidth=2.2, color="#38bdf8", label="Actual IDX Index")
    ax2.plot(test_dates, preds_actual, linewidth=2.2, linestyle="--", color="#f97316", label="LSTM Predicted Index")
    ax2.set_title(f"IDX Composite Forecasting — PyTorch LSTM (MAPE: {mape:.2f}%)", fontsize=13, fontweight="bold", color="#38bdf8")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Index Level (Points)")
    ax2.legend(facecolor="#0d1117", edgecolor="#30363d")
    ax2.grid(True, linestyle="--", alpha=0.2)
    sns.despine()
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/02_idx_actual_vs_predicted.png", dpi=300)
    plt.close()

    print(f"\n📊 Evaluasi Test Set: RMSE = {rmse:.2f} poin | MAPE = {mape:.2f}%")
    print(f"💾 Model PyTorch tersimpan di: {MODEL_PATH}")
    print("✅ 2 Grafik evaluasi Deep Learning tersimpan di folder assets/")
    print("=" * 62)


if __name__ == "__main__":
    run_training()