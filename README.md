# 🏅 Olympics 2028 Medal Prediction

A machine learning project that predicts medal counts for the **2028 Los Angeles Summer Olympics**, built with a Random Forest + Gradient Boosting ensemble and visualised through an interactive **Power BI dashboard**.

---

## 📌 Project Overview

This project analyses over 120 years of Olympic athlete data to forecast how many medals each country will win at LA 2028. It combines historical trends, lag features, and ensemble ML models to produce country-level predictions with confidence intervals.

---

## 📁 Repository Structure

```
olympic dataset/
│
├── athlete_events.csv              # Main dataset: athlete-level records (120+ years)
├── noc_regions.csv                 # NOC code → country/region mapping
│
├── olympics_predict.py             # 🔧 Full ML pipeline (train → evaluate → predict)
│
├── olympics_predictions_2028.csv   # 📊 Model output: per-country 2028 predictions
├── model_metrics.csv               # 📈 Evaluation metrics (MAE, R², RMSE, CV scores)
├── olympics_predictions_chart.png  # 🖼️ Feature importance + top-20 medal bar chart
│
├── rf_medals_model.joblib          # 💾 Saved trained Random Forest model
├── Olympics Dashboard.pbix         # 📊 Power BI dashboard file
│
└── Wallpaper/
    ├── 2028-Olympics.jpg
    └── visionary-ai-*.png / *.webp
```

---

## 🤖 Model Details

| Component | Details |
|-----------|---------|
| **Algorithm** | Random Forest + Gradient Boosting (ensemble average) |
| **Target** | Total medals & Gold medals per country per Olympics |
| **Training set** | Summer Olympics up to 2012 |
| **Test set** | 2016 Rio Olympics (held-out) |
| **Prediction** | 2028 Los Angeles Olympics |

### Key Features Used
- Previous 1 & 2 Olympics medal counts (`prev_Total_Medals`, `prev2_Total_Medals`)
- 3-game rolling average & standard deviation of medals
- Medal trend (slope over last 3 appearances)
- Athlete count (absolute & relative to median)
- Female athlete participation percentage
- Historical Gold medal lag features

### Model Performance (evaluated on 2016 Olympics)

| Metric | Value |
|--------|-------|
| **R² Score** | 0.917 |
| **MAE** | 3.46 medals |
| **RMSE** | 8.42 medals |
| **5-Fold CV R²** | 0.645 ± 0.143 |

---

## 🏆 Top 2028 Predictions (Sample)

| Rank | Country | Predicted Gold | Predicted Total |
|------|---------|---------------|----------------|
| 1 | USA | 136 | 264 |
| 2 | Germany | 48 | 147 |
| 3 | UK | 52 | 133 |
| 4 | Russia | 48 | 126 |

> Full predictions with confidence intervals are in `olympics_predictions_2028.csv`.

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy matplotlib scikit-learn joblib
```

### Run the Prediction Pipeline

```bash
# Make sure athlete_events.csv and noc_regions.csv are in the same directory
cd "olympic dataset"
python olympics_predict.py
```

This will:
1. Load and clean the historical athlete data
2. Engineer lag and rolling features per country
3. Train Random Forest + Gradient Boosting models
4. Evaluate on the held-out 2016 Olympics
5. Retrain on all data and generate 2028 predictions
6. Save `olympics_predictions_2028.csv`, `model_metrics.csv`, `olympics_predictions_chart.png`, and `rf_medals_model.joblib`

---

## 📊 Power BI Dashboard

Open `Olympics Dashboard.pbix` in **Power BI Desktop**.

The dashboard imports:
- `olympics_predictions_2028.csv` → Predictions page
- `model_metrics.csv` → Model info card
- `olympics_predictions_chart.png` → Image visual

To embed a live Python visual inside Power BI, enable **Python Scripting** under *Options → Python Scripting* and use the script snippet at the bottom of `olympics_predict.py`.

---

## 📦 Dataset Source

**Kaggle — 120 Years of Olympic History: Athletes and Results**  
[https://www.kaggle.com/datasets/heesoo37/120-years-of-olympic-history-athletes-and-results](https://www.kaggle.com/datasets/heesoo37/120-years-of-olympic-history-athletes-and-results)

| File | Records | Description |
|------|---------|-------------|
| `athlete_events.csv` | ~271,000 rows | One row per athlete per event (1896–2016) |
| `noc_regions.csv` | 230 rows | Maps NOC codes to country names |

---

## 📝 Notes

- Historical country consolidations applied: Soviet Union → Russia, East/West Germany → Germany
- Predictions include **95% confidence intervals** derived from Random Forest tree variance
- The model is trained on Summer Olympics only; Winter Olympics are excluded from predictions
- `rf_medals_model.joblib` can be loaded directly for inference without retraining

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-yellow?logo=powerbi)
![pandas](https://img.shields.io/badge/pandas-data--wrangling-150458?logo=pandas)
