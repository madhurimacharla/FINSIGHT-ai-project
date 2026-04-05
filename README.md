# 💹 FinSight AI — Financial Analysis Platform

A complete end-to-end AI-powered financial analysis web application built with Python & Streamlit.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

---

## 📁 Project Structure

```
finsight_ai/
├── app.py            # Main Streamlit application & UI
├── model.py          # Machine Learning (Linear Regression pipeline)
├── utils.py          # Data loading, cleaning & analysis utilities
├── requirements.txt  # Python dependencies
├── sample_data.csv   # Ready-to-use demo dataset
└── README.md         # This file
```

---

## ✨ Features

| Feature | Details |
|---|---|
| **Upload CSV** | Auto-detects date, amount, category columns |
| **Sample Dataset** | Built-in 12-month demo data |
| **Manual Entry** | Add transactions via form |
| **Auto Cleaning** | Fill missing values, remove duplicates |
| **Trend Chart** | Monthly spend line chart |
| **Pie Chart** | Expense distribution by category |
| **Bar Chart** | Category-wise spend comparison |
| **Heatmap** | Month × Category spend matrix |
| **Anomaly Detection** | Z-score based outlier flagging |
| **AI Insights** | Savings suggestions & budget warnings |
| **ML Forecast** | Linear Regression future expense prediction |
| **CSV Download** | Export cleaned data & forecasts |

---

## 📊 CSV Format

Your CSV should have columns similar to:

| date | category | amount | income |
|---|---|---|---|
| 2024-01-01 | Housing | 18000 | 55000 |
| 2024-01-01 | Food | 8000 | 55000 |

Column names are flexible — aliases like `transaction_date`, `expense`, `type` are auto-detected.

---

## 🤖 ML Model

- **Algorithm:** Linear Regression (scikit-learn)  
- **Features:** Month index, sine/cosine seasonality, lag-1, 3-month rolling average  
- **Split:** 80% train / 20% test (time-ordered, no shuffle)  
- **Metrics:** MAE, RMSE, R²  
- **Forecast:** Up to 12 months ahead with ±10% confidence band  

---

## 🛠 Tech Stack

- **Python 3.10+**
- **Streamlit** — UI framework
- **Pandas / NumPy** — Data processing
- **Matplotlib / Seaborn** — Visualizations  
- **Scikit-learn** — Machine learning

---

## 📸 Navigation

| Page | Description |
|---|---|
| 🏠 Home | Overview & how-to guide |
| 📂 Upload Data | CSV upload, sample data, manual entry |
| 📊 Analysis | Charts, anomaly detection, AI insights |
| 🤖 Prediction | Train model, view forecast, download results |
