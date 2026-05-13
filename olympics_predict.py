"""
=============================================================
 OLYMPICS 2028 MEDAL PREDICTION MODEL
 Predicts medal counts for Los Angeles 2028 Summer Olympics
 Uses: Random Forest + Gradient Boosting ensemble
 Output: olympics_predictions_2028.csv (import to Power BI)
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — safe for Power BI
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import joblib
import os

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────

#DATA_DIR = "olympic dataset"   # folder where you unzipped the Kaggle download

#print("Loading data...")
#df  = pd.read_csv(os.path.join(DATA_DIR, "athlete_events.csv"))
#noc = pd.read_csv(os.path.join(DATA_DIR, "noc_regions.csv"))

print("Loading data...")
df  = pd.read_csv("athlete_events.csv")
noc = pd.read_csv("noc_regions.csv")

print(f"  Rows loaded: {len(df):,}")
print(f"  Years: {df['Year'].min()} – {df['Year'].max()}")

# ─────────────────────────────────────────────
# 2. CLEAN & MERGE
# ─────────────────────────────────────────────

df = df.merge(noc[['NOC','region']], on='NOC', how='left')
df['Country'] = df['region'].fillna(df['Team'])

# Fix known mappings
fixes = {
    'Soviet Union': 'Russia',
    'East Germany': 'Germany',
    'West Germany': 'Germany',
    'Unified Germany': 'Germany',
    'Unified Team': 'Russia',
}
df['Country'] = df['Country'].replace(fixes)

# Convert medal to numeric
df['Has_Medal'] = df['Medal'].isin(['Gold','Silver','Bronze']).astype(int)
df['Medal_Score'] = df['Medal'].map({'Gold':3,'Silver':2,'Bronze':1}).fillna(0)
df['Is_Gold']   = (df['Medal'] == 'Gold').astype(int)
df['Is_Silver'] = (df['Medal'] == 'Silver').astype(int)
df['Is_Bronze'] = (df['Medal'] == 'Bronze').astype(int)

# ─────────────────────────────────────────────
# 3. AGGREGATE: Country × Olympics
# ─────────────────────────────────────────────

print("Aggregating by country × Olympics...")

agg = df.groupby(['Country','NOC','Year','Season']).agg(
    Athletes    = ('ID',          'nunique'),
    Events      = ('Event',       'nunique'),
    Total_Medals= ('Has_Medal',   'sum'),
    Gold        = ('Is_Gold',     'sum'),
    Silver      = ('Is_Silver',   'sum'),
    Bronze      = ('Is_Bronze',   'sum'),
    Medal_Score = ('Medal_Score', 'sum'),
    Avg_Age     = ('Age',         lambda x: pd.to_numeric(x, errors='coerce').mean()),
    Avg_Height  = ('Height',      lambda x: pd.to_numeric(x, errors='coerce').mean()),
    Female_Pct  = ('Sex',         lambda x: (x=='F').mean()),
).reset_index()

# ─────────────────────────────────────────────
# 4. FEATURE ENGINEERING
# ─────────────────────────────────────────────

print("Engineering lag features...")

agg = agg.sort_values(['Country','Season','Year']).reset_index(drop=True)

for col in ['Total_Medals', 'Gold', 'Athletes', 'Medal_Score']:

    agg[f'prev_{col}'] = (
        agg.groupby(['Country', 'Season'])[col].shift(1)
    )

    agg[f'prev2_{col}'] = (
        agg.groupby(['Country', 'Season'])[col].shift(2)
    )

    agg[f'rolling_avg_{col}'] = (
        agg.groupby(['Country', 'Season'])[col]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    )

    agg[f'rolling_std_{col}'] = (
        agg.groupby(['Country', 'Season'])[col]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).std().fillna(0))
    )

# Medal trend feature
def calculate_trend(series):
    trends = []

    for i in range(len(series)):
        previous = series[max(0, i-3):i]

        if len(previous) < 2:
            trends.append(0)
        else:
            slope = np.polyfit(range(len(previous)), previous, 1)[0]
            trends.append(slope)

    return pd.Series(trends, index=series.index)

agg['medal_trend'] = (
    agg.groupby(['Country', 'Season'])['Total_Medals']
    .transform(calculate_trend)
)

median_athletes = agg.groupby('Year')['Athletes'].transform('median')

agg['relative_size'] = (
    agg['Athletes'] / median_athletes.replace(0, 1)
)

print(f"  Features engineered. Dataset shape: {agg.shape}")

# ─────────────────────────────────────────────
# 5. TRAIN MODEL (Summer Olympics only)
# ─────────────────────────────────────────────

FEATURES = [
    'prev_Total_Medals', 'prev2_Total_Medals', 'rolling_avg_Total_Medals', 'rolling_std_Total_Medals',
    'prev_Gold',         'prev2_Gold',          'rolling_avg_Gold',
    'prev_Athletes',     'rolling_avg_Athletes',
    'prev_Medal_Score',  'rolling_avg_Medal_Score',
    'medal_trend',       'relative_size',
    'Female_Pct',
]

summer = agg[agg['Season'] == 'Summer'].copy()
train  = summer[summer['Year'] <= 2012].dropna(subset=FEATURES + ['Total_Medals'])
test   = summer[summer['Year'] == 2016].dropna(subset=FEATURES + ['Total_Medals'])

X_train, y_train = train[FEATURES], train['Total_Medals']
X_test,  y_test  = test[FEATURES],  test['Total_Medals']

X_train_g = train[FEATURES]
y_train_g = train['Gold']
X_test_g  = test[FEATURES]
y_test_g  = test['Gold']

print("\nTraining models...")

# --- Random Forest
rf = RandomForestRegressor(
    n_estimators=400, max_depth=7, min_samples_leaf=2,
    max_features='sqrt', random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)

rf_gold = RandomForestRegressor(
    n_estimators=400, max_depth=6, min_samples_leaf=2,
    max_features='sqrt', random_state=42, n_jobs=-1
)
rf_gold.fit(X_train_g, y_train_g)

# --- Gradient Boosting
gb = GradientBoostingRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=4,
    subsample=0.8, random_state=42
)
gb.fit(X_train, y_train)

gb_gold = GradientBoostingRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=4,
    subsample=0.8, random_state=42
)
gb_gold.fit(X_train_g, y_train_g)

# --- Ensemble (average)
pred_total = (rf.predict(X_test) + gb.predict(X_test)) / 2
pred_gold  = (rf_gold.predict(X_test_g) + gb_gold.predict(X_test_g)) / 2

# ─────────────────────────────────────────────
# 6. EVALUATE
# ─────────────────────────────────────────────

print("\n" + "="*50)
print("MODEL EVALUATION (held-out 2016 Olympics)")
print("="*50)

mae  = mean_absolute_error(y_test, pred_total)
r2   = r2_score(y_test, pred_total)
rmse = np.sqrt(mean_squared_error(y_test, pred_total))

print(f"  Total medals — MAE: {mae:.2f}  |  R²: {r2:.3f}  |  RMSE: {rmse:.2f}")

mae_g  = mean_absolute_error(y_test_g, pred_gold)
r2_g   = r2_score(y_test_g, pred_gold)
print(f"  Gold medals  — MAE: {mae_g:.2f}  |  R²: {r2_g:.3f}")

# Cross-validation score
cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring='r2')
print(f"  5-fold CV R² (RF): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# ─────────────────────────────────────────────
# 7. RETRAIN ON ALL DATA & PREDICT 2028
# ─────────────────────────────────────────────

print("\nRetraining on full dataset and predicting 2028...")

all_train = summer.dropna(subset=FEATURES + ['Total_Medals'])
X_all, y_all     = all_train[FEATURES], all_train['Total_Medals']
y_all_gold        = all_train['Gold']

rf_final      = RandomForestRegressor(n_estimators=500, max_depth=7, min_samples_leaf=2, random_state=42, n_jobs=-1)
gb_final      = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=42)
rf_gold_final = RandomForestRegressor(n_estimators=500, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1)
gb_gold_final = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=42)

rf_final.fit(X_all, y_all)
gb_final.fit(X_all, y_all)
rf_gold_final.fit(X_all, y_all_gold)
gb_gold_final.fit(X_all, y_all_gold)

# Get latest data per country for 2028 prediction
latest = summer.sort_values('Year').groupby('Country').tail(1).copy()
latest_valid = latest.dropna(subset=FEATURES)

X_pred = latest_valid[FEATURES]

pred_2028_total  = (rf_final.predict(X_pred) + gb_final.predict(X_pred)) / 2
pred_2028_gold   = (rf_gold_final.predict(X_pred) + gb_gold_final.predict(X_pred)) / 2

# Uncertainty estimate: std dev of individual tree predictions (RF)
all_tree_preds = np.array([tree.predict(X_pred) for tree in rf_final.estimators_])
uncertainty     = all_tree_preds.std(axis=0)

# Build output dataframe
predictions = latest_valid[['Country','NOC']].copy().reset_index(drop=True)
X_pred = X_pred.reset_index(drop=True)

predictions['Predicted_Total_Medals_2028'] = np.clip(pred_2028_total, 0, None).round().astype(int)
predictions['Predicted_Gold_2028']         = np.clip(pred_2028_gold,  0, None).round().astype(int)
predictions['Predicted_Silver_2028']       = np.clip(
    predictions['Predicted_Total_Medals_2028'] - predictions['Predicted_Gold_2028'], 0, None)
predictions['Confidence_Interval_Low']     = np.clip(pred_2028_total - 1.96*uncertainty, 0, None).round().astype(int)
predictions['Confidence_Interval_High']    = (pred_2028_total + 1.96*uncertainty).round().astype(int)
predictions['Historical_Avg_Medals']       = X_pred['rolling_avg_Total_Medals'].round(1).values
predictions['Trend']                       = X_pred['medal_trend'].round(2).values
predictions['Year']                        = 2028
predictions['Season']                      = 'Summer'
predictions['City']                        = 'Los Angeles'

# Rank
predictions['Predicted_Rank'] = predictions['Predicted_Total_Medals_2028'].rank(ascending=False).astype(int)
predictions = predictions.sort_values('Predicted_Total_Medals_2028', ascending=False)

# ─────────────────────────────────────────────
# 8. PRINT TOP 20 PREDICTIONS
# ─────────────────────────────────────────────

print("\n" + "="*65)
print("  2028 LOS ANGELES OLYMPIC MEDAL PREDICTIONS — TOP 20")
print("="*65)
print(f"{'Rank':<5} {'Country':<25} {'Gold':<6} {'Total':<7} {'CI Low–High'}")
print("-"*65)
for _, row in predictions.head(20).iterrows():
    print(f"  {row['Predicted_Rank']:<4} {row['Country']:<25} {row['Predicted_Gold_2028']:<6} "
          f"{row['Predicted_Total_Medals_2028']:<7} {row['Confidence_Interval_Low']}–{row['Confidence_Interval_High']}")

# ─────────────────────────────────────────────
# 9. FEATURE IMPORTANCE CHART
# ─────────────────────────────────────────────

feat_imp = pd.Series(rf_final.feature_importances_, index=FEATURES).sort_values(ascending=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Olympics 2028 Prediction Model', fontsize=14, fontweight='bold')

# Feature importance
axes[0].barh(feat_imp.index, feat_imp.values, color='#185FA5')
axes[0].set_title('Feature Importance (Random Forest)')
axes[0].set_xlabel('Importance')
axes[0].set_xlim(0, feat_imp.values.max() * 1.15)
for i, v in enumerate(feat_imp.values):
    axes[0].text(v + 0.002, i, f'{v:.3f}', va='center', fontsize=8)

# Top 20 predictions bar chart
top20 = predictions.head(20)
colors = ['#EF9F27' if g > 0 else '#185FA5' for g in top20['Predicted_Gold_2028']]
axes[1].barh(top20['Country'][::-1], top20['Predicted_Total_Medals_2028'][::-1], color='#185FA5', label='Total')
axes[1].barh(top20['Country'][::-1], top20['Predicted_Gold_2028'][::-1],          color='#EF9F27', label='Gold')
axes[1].errorbar(
    top20['Predicted_Total_Medals_2028'][::-1],
    range(len(top20)),
    xerr=[
        top20['Predicted_Total_Medals_2028'][::-1].values - top20['Confidence_Interval_Low'][::-1].values,
        top20['Confidence_Interval_High'][::-1].values    - top20['Predicted_Total_Medals_2028'][::-1].values,
    ],
    fmt='none', color='gray', alpha=0.5, capsize=3, linewidth=1
)
axes[1].set_title('Top 20 Predicted Medal Counts — 2028')
axes[1].set_xlabel('Predicted Medals')
axes[1].legend()

plt.tight_layout()
plt.savefig('olympics_predictions_chart.png', dpi=150, bbox_inches='tight')
print("\n  Chart saved: olympics_predictions_chart.png")

# ─────────────────────────────────────────────
# 10. SAVE OUTPUTS
# ─────────────────────────────────────────────

# Main predictions CSV (import this into Power BI)
predictions.to_csv('olympics_predictions_2028.csv', index=False)
print("  Predictions CSV saved: olympics_predictions_2028.csv")

# Model evaluation metrics CSV (for Power BI model info page)
metrics_df = pd.DataFrame([{
    'Metric':            'Total Medals Prediction',
    'MAE':               round(mae,  2),
    'R2_Score':          round(r2,   3),
    'RMSE':              round(rmse, 2),
    'CV_R2_Mean':        round(cv_scores.mean(), 3),
    'CV_R2_Std':         round(cv_scores.std(),  3),
    'Training_Samples':  len(X_all),
    'Countries_Predicted': len(predictions),
    'Olympic_Year_Pred': 2028,
    'Host_City':         'Los Angeles',
}])
metrics_df.to_csv('model_metrics.csv', index=False)
print("  Model metrics saved: model_metrics.csv")

# Save trained model
joblib.dump(rf_final, 'rf_medals_model.joblib')
print("  Model saved: rf_medals_model.joblib")

print("\n✓ All done! Import these files into Power BI:")
print("  1. olympics_predictions_2028.csv  → Page 3 (Predictions)")
print("  2. model_metrics.csv              → Page 3 (Model info card)")
print("  3. olympics_predictions_chart.png → Insert as Image visual")


# ─────────────────────────────────────────────
# BONUS: Power BI Python Visual Script
# ─────────────────────────────────────────────
"""
PASTE THIS INTO A POWER BI PYTHON VISUAL:
(Enable Python scripting in Options → Python Scripting first)

Fields to drag into the Python visual:
  - Country
  - Predicted_Total_Medals_2028
  - Predicted_Gold_2028
  - Confidence_Interval_Low
  - Confidence_Interval_High

import matplotlib.pyplot as plt
import numpy as np

top = dataset.sort_values('Predicted_Total_Medals_2028', ascending=False).head(20)
fig, ax = plt.subplots(figsize=(8, 6))

ax.barh(top['Country'][::-1], top['Predicted_Total_Medals_2028'][::-1],
        color='#185FA5', alpha=0.8, label='Total medals')
ax.barh(top['Country'][::-1], top['Predicted_Gold_2028'][::-1],
        color='#EF9F27', alpha=0.9, label='Gold medals')
ax.errorbar(
    top['Predicted_Total_Medals_2028'][::-1], range(len(top)),
    xerr=[
        top['Predicted_Total_Medals_2028'][::-1].values - top['Confidence_Interval_Low'][::-1].values,
        top['Confidence_Interval_High'][::-1].values    - top['Predicted_Total_Medals_2028'][::-1].values,
    ],
    fmt='none', color='gray', capsize=3, alpha=0.6
)
ax.set_title('2028 LA Olympics — Predicted Medal Table', fontsize=12)
ax.set_xlabel('Predicted Medals')
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()
"""
