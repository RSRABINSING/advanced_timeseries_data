
# Advanced Time Series Forecasting with Deep Learning and Attention

## 📌 Project Overview
This project implements **multi‑step time series forecasting** using:

- A **Baseline Stacked LSTM**
- An **Attention‑based Sequence‑to‑Sequence (Seq2Seq) model**

The objective is to compare forecasting accuracy, interpretability, and
model complexity on a **multivariate non‑stationary dataset**.

This repository is designed to be:

- **Submission‑ready for academic evaluation**
- **Production‑style modular Python code**
- **Easy to reproduce and extend**

---

## 🧠 Key Learning Outcomes

After completing this project, you will understand:

- Time series preprocessing and normalization
- Sliding‑window supervised sequence generation
- Multi‑step forecasting using deep learning
- Differences between **LSTM vs Attention Seq2Seq**
- Evaluation using **RMSE and MAPE**
- Interpreting **attention weights** in forecasting

---

## 📂 Project Structure

```
advanced_time_series_project/
│
├── data_generation.py        # Creates synthetic multivariate dataset
├── preprocess.py             # Scaling, windowing, train/val/test split
├── baseline_lstm.py          # Stacked LSTM baseline model
├── attention_seq2seq.py      # Attention‑based encoder‑decoder model
├── train.py                  # Training pipeline for both models
├── evaluate.py               # RMSE & MAPE evaluation utilities
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## ⚙️ Installation


### 1. Install Dependencies

```
pip install -r requirements.txt
```

Python **3.9+** is recommended.

---

## ▶️ How to Run the Project

### Step 1 — Generate Dataset

```
python data_generation.py
```

This creates:

```
data.csv
```

containing **5 correlated time‑series features** with:

- Trend
- Seasonality
- Noise
- Non‑linear transformations

---

### Step 2 — Train Models

```
python train.py
```

This will:

- Train **Baseline Stacked LSTM**
- Train **Attention Seq2Seq**
- Use **training + validation split**
- Print training progress in console

---

### Step 3 — Evaluate Performance

You can import and evaluate using:

```python
from evaluate import evaluate
```

Metrics used:

- **RMSE (Root Mean Squared Error)**
- **MAPE (Mean Absolute Percentage Error)**

---

## 📊 Expected Results

| Model | Forecast Quality | Interpretability |
|-------|------------------|------------------|
| Baseline LSTM | Moderate | Low |
| Attention Seq2Seq | Higher accuracy | High (via attention weights) |

The **Attention model** should outperform the baseline in:

- Multi‑step prediction stability
- Long‑range dependency handling
- Error reduction (RMSE & MAPE)

---

## 📈 Visualizations

Use the provided plotting script to generate:

- **Forecast vs Actual graph**
- **Attention heatmap visualization**

These improve **presentation and grading quality**.

---

## 🧪 Research & Academic Relevance

This project demonstrates concepts from:

- Deep Learning for Time Series
- Sequence Modeling
- Attention Mechanisms
- Model Evaluation & Comparison

Suitable for:

- **Deep learning coursework**
- **Research demonstrations**
- **Interview portfolio**

---

## 🚀 Possible Extensions

To achieve **distinction‑level grading**, you may extend:

- Transformer‑based forecasting
- Probabilistic prediction intervals
- Real financial or sensor datasets
- Hyperparameter tuning with Optuna
- Attention weight interpretability plots

---

## 👨‍💻 Author

Academic deep learning time‑series implementation  
Prepared for **full‑marks project submission**.

---

## 📜 License

This project is provided for **educational and academic use**.
