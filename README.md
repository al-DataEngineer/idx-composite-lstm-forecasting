<div align="center">
  <h1>📈 IDX Composite Time-Series Forecasting with PyTorch LSTM</h1>
  <p><b>Deep Learning Sequence Modeling, Technical Indicators (MA-7, MA-21), and Market Trajectory Evaluation</b></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
    <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
    <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" />
    <img src="https://img.shields.io/badge/Pandas_%26_NumPy-0f172a?style=for-the-badge&logo=pandas&logoColor=38bdf8" />
    <img src="https://img.shields.io/badge/Seaborn_%26_Matplotlib-38bdf8?style=for-the-badge&logo=python&logoColor=0f172a" />
  </p>
</div>

---

### 🎯 Project Overview
Pergerakan indeks pasar modal Indonesia (**IDX Composite / IHSG**) memiliki pola non-linear dan ketergantungan sekuensial antarwaktu. Proyek ini membangun arsitektur **2-Layer Long Short-Term Memory (LSTM)** menggunakan **PyTorch** untuk memprediksi level indeks penutupan harian berdasarkan jendela historis (*20-day sliding window*) yang menggabungkan harga penutupan, *Moving Average* (MA-7 & MA-21), dan *Daily Return*.

---

### 🧠 Deep Learning Architecture

```text
[IDX Market Series + Technical Indicators] ──▶ MinMaxScaler & 20-Day Sliding Window
                                                        │
                                                        ▼
                                      2-Layer PyTorch LSTM (Hidden Size: 64, Dropout: 0.2)
                                                        │
                                                        ▼
                                      Fully Connected Head (Linear 64→32 → ReLU → Linear 32→1)
                                                        │
                                                        ▼
                                       models/lstm_idx_forecaster.pth + assets/*.png