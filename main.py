import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
# =============================================================================
# Student Performance Predictor — main.py
# Predict a student's average score using Linear Regression
# =============================================================================

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend – no GUI popup
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---------------------------------------------------------------------------
# 0. Paths
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join("data", "student-scores.csv")
SCREENSHOTS_DIR = "screenshots"
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

# ===========================================================================
# 1. DATA LOADING
# ===========================================================================
print("=" * 60)
print("  STUDENT PERFORMANCE PREDICTOR — ML PIPELINE")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[1] Data Loaded Successfully")
print(f"    Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")

# ===========================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ===========================================================================
print("\n[2] Exploratory Data Analysis")
print("-" * 40)
print("  Shape     :", df.shape)
print("\n  Data Types:\n", df.dtypes.to_string())
print("\n  Statistical Summary:\n", df.describe().round(2).to_string())
print("\n  Null Values:\n", df.isnull().sum().to_string())

# Score columns — we will predict the average of all subject scores
SCORE_COLS = [
    "math_score", "history_score", "physics_score",
    "chemistry_score", "biology_score", "english_score", "geography_score"
]

df["average_score"] = df[SCORE_COLS].mean(axis=1).round(2)
print(f"\n  Target column 'average_score' created.")
print(f"  average_score stats:\n{df['average_score'].describe().round(2)}")

# Correlation matrix on numeric features
print("\n  Correlation with average_score (numeric features):")
num_corr = df.select_dtypes(include="number").corr()["average_score"].sort_values(ascending=False)
print(num_corr.to_string())

# ===========================================================================
# 3. DATA PREPROCESSING
# ===========================================================================
print("\n[3] Data Preprocessing")
print("-" * 40)

# Drop non-predictive identifier columns
DROP_COLS = ["id", "first_name", "last_name", "email"] + SCORE_COLS
df_model = df.drop(columns=DROP_COLS)

# Encode categorical string columns with LabelEncoder
le = LabelEncoder()
cat_cols = df_model.select_dtypes(include="object").columns.tolist()
print(f"  Categorical columns to encode: {cat_cols}")
for col in cat_cols:
    df_model[col] = le.fit_transform(df_model[col].astype(str))

# Convert bool columns to int (compatible with pandas 2.x)
bool_cols = [c for c in df_model.columns if str(df_model[c].dtype) in ("bool", "boolean")]
for col in bool_cols:
    df_model[col] = df_model[col].astype(int)

print(f"  Final feature columns: {[c for c in df_model.columns if c != 'average_score']}")
print(f"  Missing values after preprocessing: {df_model.isnull().sum().sum()}")

# ===========================================================================
# 4. FEATURE SELECTION & TRAIN / TEST SPLIT
# ===========================================================================
print("\n[4] Feature Selection & Train/Test Split")
print("-" * 40)

feature_cols = [c for c in df_model.columns if c != "average_score"]
X = df_model[feature_cols]
y = df_model["average_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"  Training samples : {X_train.shape[0]}")
print(f"  Testing  samples : {X_test.shape[0]}")

# ===========================================================================
# 5. MODEL TRAINING — LINEAR REGRESSION
# ===========================================================================
print("\n[5] Model Training — Linear Regression")
print("-" * 40)

model = LinearRegression()
model.fit(X_train, y_train)
print("  Model trained successfully.")

# ===========================================================================
# 6. EVALUATION
# ===========================================================================
print("\n[6] Model Evaluation")
print("-" * 40)

y_pred = model.predict(X_test)

r2   = r2_score(y_test, y_pred)
mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"  R² Score : {r2:.4f}")
print(f"  MAE      : {mae:.4f}")
print(f"  RMSE     : {rmse:.4f}")

# ===========================================================================
# 7. VISUALIZATIONS (saved to screenshots/)
# ===========================================================================
print("\n[7] Generating & Saving Visualizations")
print("-" * 40)

sns.set_theme(style="darkgrid", palette="muted")

# --- 7a. Correlation Heatmap ---
numeric_df = df.select_dtypes(include="number")
plt.figure(figsize=(12, 9))
corr_matrix = numeric_df.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt=".2f",
    cmap="coolwarm", linewidths=0.5, annot_kws={"size": 8}
)
plt.title("Correlation Heatmap — Student Scores Dataset", fontsize=14, fontweight="bold")
plt.tight_layout()
path1 = os.path.join(SCREENSHOTS_DIR, "1_correlation_heatmap.png")
plt.savefig(path1, dpi=150)
plt.close()
print(f"  Saved: {path1}")

# --- 7b. Actual vs Predicted Scatter Plot ---
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color="#4C9BE8", edgecolors="white", linewidths=0.4, s=60)
min_val = min(y_test.min(), y_pred.min()) - 2
max_val = max(y_test.max(), y_pred.max()) + 2
plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5, label="Perfect Prediction")
plt.xlabel("Actual Average Score", fontsize=12)
plt.ylabel("Predicted Average Score", fontsize=12)
plt.title("Actual vs Predicted Scores", fontsize=14, fontweight="bold")
plt.legend()
plt.tight_layout()
path2 = os.path.join(SCREENSHOTS_DIR, "2_actual_vs_predicted.png")
plt.savefig(path2, dpi=150)
plt.close()
print(f"  Saved: {path2}")

# --- 7c. Score Distribution Histogram ---
plt.figure(figsize=(10, 6))
for col in SCORE_COLS:
    sns.kdeplot(df[col], label=col.replace("_score", "").capitalize(), fill=False, linewidth=1.5)
sns.histplot(df["average_score"], bins=30, kde=True, color="#E84C4C", alpha=0.4, label="Average Score")
plt.xlabel("Score", fontsize=12)
plt.ylabel("Density / Count", fontsize=12)
plt.title("Score Distribution by Subject", fontsize=14, fontweight="bold")
plt.legend(fontsize=9)
plt.tight_layout()
path3 = os.path.join(SCREENSHOTS_DIR, "3_score_distribution.png")
plt.savefig(path3, dpi=150)
plt.close()
print(f"  Saved: {path3}")

# --- 7d. Feature Importance Bar Chart (model coefficients) ---
coef_df = pd.DataFrame({
    "Feature": feature_cols,
    "Coefficient": model.coef_
}).sort_values("Coefficient", key=abs, ascending=True)

colors = ["#E84C4C" if c < 0 else "#4C9BE8" for c in coef_df["Coefficient"]]
plt.figure(figsize=(9, 6))
bars = plt.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors, edgecolor="white")
plt.axvline(0, color="black", linewidth=0.8, linestyle="--")
plt.xlabel("Coefficient Value (Impact on Average Score)", fontsize=11)
plt.title("Feature Importance — Linear Regression Coefficients", fontsize=14, fontweight="bold")
plt.tight_layout()
path4 = os.path.join(SCREENSHOTS_DIR, "4_feature_importance.png")
plt.savefig(path4, dpi=150)
plt.close()
print(f"  Saved: {path4}")

# ===========================================================================
# 8. FINAL SUMMARY
# ===========================================================================
print("\n" + "=" * 60)
print("  RESULTS SUMMARY")
print("=" * 60)
print(f"  Algorithm  : Linear Regression")
print(f"  R² Score   : {r2:.4f}  ({r2 * 100:.2f}% variance explained)")
print(f"  MAE        : {mae:.4f}  (avg absolute error in score points)")
print(f"  RMSE       : {rmse:.4f}  (root mean squared error)")
print(f"\n  Visualizations saved to: {SCREENSHOTS_DIR}/")
print("=" * 60)
print("  Pipeline completed successfully!")
print("=" * 60)
