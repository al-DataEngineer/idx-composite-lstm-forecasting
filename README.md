<div align="center">

# 📈 IDX Composite Time-Series Forecasting
### Deep Learning Sequence Modeling with 2-Layer PyTorch LSTM

<p>
  <a href="#-project-overview">Overview</a> •
  <a href="#-deep-learning-architecture">Architecture</a> •
  <a href="#-feature-engineering--dataset">Dataset</a> •
  <a href="#-evaluation--visual-diagnostics">Results</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-roadmap">Roadmap</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/Pandas_%26_NumPy-Data_Pipeline-0f172a?style=for-the-badge&logo=pandas&logoColor=38bdf8" alt="Pandas and NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib_%26_Seaborn-Dark_UI-38bdf8?style=for-the-badge&logo=python&logoColor=0f172a" alt="Matplotlib and Seaborn" />
</p>

</div>

---

## 📊 At a Glance

| Metric / Specification | Value | Details |
| :--- | :--- | :--- |
| **Architecture** | **2-Layer LSTM + MLP Head** | `Hidden Size: 64` · `Dropout: 0.2` · `Linear(64→32→1)` |
| **Forecasting Horizon** | **Next-Day Close ($t+1$)** | `20-Day` sliding window across `4` market features |
| **Dataset Span** | **1,000 Business Days** | `2023-01-30` → `2026-11-27` (`80/20` chronological split) |
| **Out-of-Sample MAPE** | **7.40%** | Evaluated on unseen chronological test trajectory |
| **Saved Artifacts** | **Model + High-DPI Charts** | `models/lstm_idx_forecaster.pth` & `assets/*.png` (`300 DPI`) |

---

## 🎯 Project Overview

Pergerakan indeks pasar modal Indonesia (**IDX Composite / IHSG**) memiliki dinamika non-linear, volatilitas musiman, serta ketergantungan sekuensial antarwaktu. Proyek ini mengimplementasikan pipeline *Deep Learning* berbasis **PyTorch** untuk memodelkan dan memprediksi level indeks penutupan harian menggunakan arsitektur **2-Layer Long Short-Term Memory (LSTM)**.

### Key Engineering Principles
- **Zero Data Leakage**: Pembagian data dilakukan secara kronologis (`80%` Train / `20%` Test) tanpa pengacakan (*shuffle*), dengan `MinMaxScaler` yang di-*fit* **hanya pada data latih** sebelum ditransformasikan ke data uji.
- **Technical Indicator Enrichment**: Menggabungkan harga penutupan (*Close*) dengan sinyal tren jangka pendek (*MA-7*), tren menengah (*MA-21*), dan momentum harian (*Daily Return*).
- **Reproducible Pipeline**: *Random seed* dikunci (`np.random.seed(42)` & `torch.manual_seed(42)`) untuk menjamin konsistensi hasil eksperimen dan *artifact* visual.

---

## 🧠 Deep Learning Architecture

### End-to-End Pipeline Flow

```mermaid
flowchart LR
    A["IDX Market Series<br/>(1,000 Business Days)"] --> B["Feature Engineering<br/>(Close, MA-7, MA-21, Return)"]
    B --> C["Chronological Split<br/>80% Train / 20% Test"]
    C --> D["MinMaxScaler<br/>(Fit on Train Only)"]
    D --> E["20-Day Sliding Window<br/>Tensor (Batch, 20, 4)"]
    E --> F["2-Layer PyTorch LSTM<br/>Hidden: 64 | Dropout: 0.2"]
    F --> G["FC Regression Head<br/>Linear(64→32) → ReLU → Linear(32→1)"]
    G --> H["Inverse Scaling &<br/>RMSE / MAPE Evaluation"]
```

### Model & Training Hyperparameters

| Component | Configuration | Rationale |
| :--- | :--- | :--- |
| **Input Dimensions** | `input_size = 4`, `seq_length = 20` | Menangkap konteks 4 minggu hari bursa untuk 4 fitur teknikal |
| **Recurrent Backbone** | `nn.LSTM(4, 64, num_layers=2, dropout=0.2)` | Mempelajari dependensi jangka pendek & menengah sekaligus mencegah *overfitting* |
| **Regression Head** | `Linear(64, 32) → ReLU → Linear(32, 1)` | Memetakan *final hidden state* ($h_T$) ke prediksi indeks skalar |
| **Optimizer & Loss** | `Adam (lr=0.002)` · `MSELoss` | Konvergensi stabil untuk regresi sekuensial kontinu |
| **Training Schedule** | `45 Epochs` · `Batch Size = 32` · `shuffle=False` | Menjaga struktur urutan waktu selama proses optimasi |

---

## 🗂️ Feature Engineering & Dataset

Dataset tersimpan di [`data/processed/idx_composite_clean.csv`](data/processed/idx_composite_clean.csv) dengan **1.000 baris** hari kerja (`2023-01-30` hingga `2026-11-27`) dan skema fitur berikut:

| Column | Type | Description | Role in Model |
| :--- | :--- | :--- | :--- |
| `date` | `datetime` | Tanggal hari bursa (Senin–Jumat) | Indeks kronologis & *plotting* |
| `close` | `float64` | Level indeks penutupan harian (poin) | **Target** & fitur utama |
| `volume` | `int64` | Volume transaksi harian pasar | Konteks likuiditas pasar |
| `ma_7` | `float64` | *Simple Moving Average* 7 hari | Sinyal momentum jangka pendek |
| `ma_21` | `float64` | *Simple Moving Average* 21 hari | Sinyal tren jangka menengah |
| `daily_return` | `float64` | Persentase perubahan harian (`pct_change`) | Indikator volatilitas & arah harian |

---

## 📈 Evaluation & Visual Diagnostics

Seluruh visualisasi dihasilkan secara otomatis pada resolusi `300 DPI` dengan tema *dark-mode* (`#0d1117`) agar siap disajikan untuk dokumentasi teknis maupun portofolio.

### 1. Training vs. Validation Loss Curve
![PyTorch LSTM Learning Curve](assets/01_lstm_learning_curve.png)

> **Diagnostic Insight:** *Training MSE* turun cepat dan stabil mendekati nol dalam 10 epoch pertama, sementara *Validation MSE* menurun secara konsisten hingga epoch ke-45 tanpa indikasi divergensi (*overfitting*).

---

### 2. Actual vs. Predicted IDX Composite Trajectory
![IDX Composite Actual vs Predicted](assets/02_idx_actual_vs_predicted.png)

> **Diagnostic Insight:** Model berhasil menangkap arah tren makro (*uptrend*, konsolidasi, hingga *pullback* di kuartal akhir) dengan **MAPE 7.40%**. Selisih amplitudo pada puncak reli (`>10,000` poin) mencerminkan karakteristik *bounded scaling* dari `MinMaxScaler` ketika harga uji menembus batas atas rentang data latih—sebuah *insight* penting untuk iterasi produksi berikutnya.

---

## 📁 Project Structure

```text
idx-composite-lstm-forecasting/
├── assets/
│   ├── 01_lstm_learning_curve.png       # Kurva Training vs Validation MSE (300 DPI)
│   └── 02_idx_actual_vs_predicted.png   # Grafik Perbandingan Aktual vs Prediksi LSTM
├── data/
│   └── processed/
│       └── idx_composite_clean.csv      # Dataset historis IDX + indikator teknikal (1.000 hari)
├── models/
│   └── lstm_idx_forecaster.pth          # Saved PyTorch model state_dict
├── src/
│   └── train_lstm.py                    # Pipeline end-to-end: data, training, evaluasi & plotting
├── .gitignore
├── requirements.txt                     # Dependensi Python
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/al-DataEngineer/idx-composite-lstm-forecasting.git
cd idx-composite-lstm-forecasting
```

### 2. Setup Virtual Environment & Install Dependencies
```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run Training & Evaluation Pipeline
```bash
python src/train_lstm.py
```
Script ini akan secara otomatis memproses dataset, melatih model **PyTorch LSTM** selama 45 epoch (menggunakan GPU CUDA jika tersedia, atau CPU), menyimpan bobot model ke `models/lstm_idx_forecaster.pth`, serta memperbarui grafik evaluasi di folder `assets/`.

---

## 🚀 Roadmap & Future Enhancements

- [ ] **Live Market Integration**: Menghubungkan pipeline dengan data historis IHSG (`^JKSE`) melalui `yfinance` atau API pasar modal.
- [ ] **Regime-Shift Scaling**: Menguji transformasi berbasis *log-return* atau `RobustScaler` agar model tetap adaptif saat indeks menembus rekor tertinggi (*all-time high*).
- [ ] **Walk-Forward Validation**: Implementasi *expanding window cross-validation* untuk evaluasi stabilitas model lintas rezim pasar.
- [ ] **Inference API**: Membungkus `models/lstm_idx_forecaster.pth` ke dalam layanan REST API menggunakan **FastAPI** untuk prediksi harian otomatis.

---

<div align="center">
  <sub>Built with PyTorch & Python · Maintained by <a href="https://github.com/al-DataEngineer">al-DataEngineer</a></sub>
</div>
