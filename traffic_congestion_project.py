"""
=====================================================================
 TRAFFIC CONGESTION PREDICTION AND CLASSIFICATION
 USING VEHICLE VOLUME AND ROAD CAPACITY
=====================================================================
 Full Python program for the final project.

 Pipeline (in execution order):
   STEP 1  Load dataset + Exploratory Data Analysis (EDA)
   STEP 2  DATA CLEANING
           2.1  Missing data
           2.2  Duplicate handling
           2.3  Noise data (domain-rule validation)
           2.4  Redundancy (correlation scan + VIF)
           2.5  Outlier detection (IQR capping)
   STEP 3  PREPROCESSING
           3.1  Categorical encoding (one-hot + ordinal target)
           3.2  Train/test split (stratified)
           3.3  Scaling (StandardScaler, fit on train only)
   STEP 4  CLASSIFICATION MODEL DEVELOPMENT (5 models)
   STEP 5  MODEL EVALUATION (accuracy, macro precision/recall/F1)
   STEP 6  GRAPHS (confusion matrices, model comparison, importance)
   STEP 7  RESULTS (summary table, best model, saved artifacts)

 How to run:   python traffic_congestion_project.py
 Requirements: pandas, numpy, matplotlib, seaborn, scikit-learn, joblib
=====================================================================
"""

import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")          # render figures to files (no GUI needed)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

# ---------------------------------------------------------------------
# SECTION 0: CONFIGURATION
# ---------------------------------------------------------------------
RANDOM_STATE = 42          # fixed seed -> results are reproducible
TARGET = "Traffic_Condition"
CSV_PATH = "Traffic_Flow_Dataset.csv"          # adjust if your file differs
if not os.path.exists(CSV_PATH):               # fallback for project folder layout
    CSV_PATH = os.path.join("..", "upload", "Traffic_Flow_Dataset.csv")

os.makedirs("figures", exist_ok=True)          # graphs are saved here
os.makedirs("artifacts", exist_ok=True)        # trained model + scaler saved here


# ---------------------------------------------------------------------
# STEP 1: LOAD DATASET AND EXPLORATORY DATA ANALYSIS (EDA)
# ---------------------------------------------------------------------
print("=" * 70)
print("STEP 1: LOAD DATASET AND EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 70)

df = pd.read_csv(CSV_PATH)

print(f"Dataset shape            : {df.shape[0]} rows x {df.shape[1]} columns")
print(f"Columns                  : {list(df.columns)}\n")
print("--- Data types and non-null counts ---")
df.info()
print()
print("--- Statistical summary (numeric columns) ---")
print(df.describe().T.round(2))

# Class balance: how many rows belong to each congestion class.
# IMPORTANT: the classes are imbalanced (Medium ~58%, High ~10%),
# which is why we evaluate with macro-averaged F1 later, not accuracy alone.
print("\n--- Class balance of the target variable ---")
print(df[TARGET].value_counts())

# --- Graph 1: target class distribution -------------------------------
fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
counts = df[TARGET].value_counts().reindex(["Low", "Medium", "High"])
bars = ax.bar(counts.index, counts.values,
              color=["#2e7d32", "#f9a825", "#c62828"])
for b in bars:                                  # put the number on top of each bar
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 20,
            f"{int(b.get_height())}", ha="center", fontsize=10)
ax.set_title("Graph 1. Traffic Condition Class Distribution (n = 4,000)")
ax.set_ylabel("Number of records")
fig.savefig("figures/fig1_class_distribution.png", dpi=160)

# --- Graph 2: EDA scatter - where do the classes live? -----------------
# Density vs Speed, colored by congestion class. Visually confirms the
# domain intuition: HIGH congestion = high vehicle density + low speed.
fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
colors = {"Low": "#2e7d32", "Medium": "#f9a825", "High": "#c62828"}
for cls in ["Low", "Medium", "High"]:
    sub = df[df[TARGET] == cls]
    ax.scatter(sub["Average_Speed"], sub["Vehicle_Density"],
               s=8, alpha=0.45, label=cls, color=colors[cls])
ax.set_xlabel("Average Speed (km/h)")
ax.set_ylabel("Vehicle Density")
ax.set_title("Graph 2. Congestion Classes in the Speed-Density Plane")
ax.legend(title="Traffic Condition")
fig.savefig("figures/fig2_eda_scatter.png", dpi=160)

# ---------------------------------------------------------------------
# STEP 2: DATA CLEANING
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 2: DATA CLEANING")
print("=" * 70)

# --- 2.1 MISSING DATA --------------------------------------------------
# Strategy: numeric -> median (robust to outliers/skew),
#           categorical -> mode (most frequent value).
# If a column had no missing values, nothing is changed (verified below).
print("\n[2.1] MISSING DATA")
missing_counts = df.isnull().sum()
print("Missing values per column:")
print(missing_counts[missing_counts > 0] if missing_counts.sum() > 0
      else "  -> none found (dataset is complete)")
if missing_counts.sum() > 0:
    num_cols_na = df.select_dtypes(include="number").columns
    cat_cols_na = df.select_dtypes(include="object").columns.drop(TARGET)
    df[num_cols_na] = df[num_cols_na].fillna(df[num_cols_na].median())
    for c in cat_cols_na:
        df[c] = df[c].fillna(df[c].mode().iloc[0])
    print("Missing values remaining:", int(df.isnull().sum().sum()))

# --- 2.2 DUPLICATE HANDLING ---------------------------------------------
# A duplicate row adds no new information and can bias the model
# toward repeated observations, so exact duplicates are removed.
print("\n[2.2] DUPLICATE HANDLING")
n_dup = int(df.duplicated().sum())
print(f"Exact duplicate rows found: {n_dup}")
if n_dup > 0:
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Rows after removing duplicates: {len(df)}")
else:
    print("  -> nothing to remove (verified, not assumed)")

# --- 2.3 NOISE DATA (domain-rule validation) -----------------------------
# Noise = values that are IMPOSSIBLE in the real world, e.g. a negative
# speed. Rules are defined PER COLUMN (domain knowledge), never applied
# blindly: e.g. Sin_Time/Cos_Time are legitimately negative because they
# are sine/cosine values - a blanket "< 0 is noise" rule would be wrong.
print("\n[2.3] NOISE DATA (impossible-value detection)")
DOMAIN_RULES = {                       # column: (min plausible, max plausible)
    "Vehicle_Density":   (0, np.inf),      # vehicles cannot be negative
    "Average_Speed":     (0, 250),         # km/h, far above any road limit
    "Traffic_Flow_Rate": (0, np.inf),      # veh/h cannot be negative
    "Temperature":       (-50, 60),        # deg C, plausible climate range
    "Visibility":        (0, np.inf),      # metres cannot be negative
    "Signal_Strength":   (0, 100),         # quality index range
    "Latency":           (0, np.inf),      # ms cannot be negative
    "Packet_Loss":       (0, 100),         # percentage range
    "Hour_of_Day":       (0, 23),          # 24-hour clock
    "Is_Peak_Hour":      (0, 1),           # binary flag
    "Sin_Time":          (-1, 1),          # sine output range
    "Cos_Time":          (-1, 1),          # cosine output range
}
total_noise = 0
for col, (lo, hi) in DOMAIN_RULES.items():
    bad = ~df[col].between(lo, hi)
    if bad.any():
        total_noise += int(bad.sum())
        print(f"  {col}: {int(bad.sum())} impossible values -> replaced by median")
        df.loc[bad, col] = df[col].median()
print(f"Total noise values found: {total_noise}"
      f"{'  -> dataset is clean' if total_noise == 0 else ''}")

# --- 2.4 REDUNDANCY (correlation scan + VIF + exact-formula test) ---------
# A redundant feature carries information that other features already
# contain. THREE complementary checks are used, because each catches what
# the others miss:
#   (a) pairwise correlation scan (|r| > 0.90) - catches LINEAR duplicates
#   (b) Variance Inflation Factor (VIF > 10)   - catches multicollinearity
#   (c) exact-formula verification             - proves a column is DERIVED
#       from others (non-linear or multiplicative relations hide from (a)/(b))
print("\n[2.4] REDUNDANCY DETECTION")

num_features = df.select_dtypes(include="number").columns.drop(TARGET, errors="ignore")
num_features = [c for c in num_features if c != TARGET]

# (a) pairwise linear correlation scan
corr = df[num_features].corr()
print("(a) Pairwise correlation scan (threshold |r| > 0.90):")
found = False
for i in range(len(num_features)):
    for j in range(i + 1, len(num_features)):
        r = corr.iloc[i, j]
        if abs(r) > 0.90:
            print(f"  {num_features[i]} <-> {num_features[j]}: r = {r:.3f}")
            found = True
if not found:
    # report the strongest pair that exists, as evidence the scan really ran
    mask = np.abs(corr.values) > 0            # exclude self-correlations
    np.fill_diagonal(mask, False)
    i0, j0 = np.unravel_index(np.argmax(mask * np.abs(corr.values)), mask.shape)
    print(f"  -> no pair exceeds |r| = 0.90 (strongest pair: "
          f"{num_features[i0]} vs {num_features[j0]}, r = {corr.iloc[i0, j0]:.2f})")

# Graph 3: correlation heatmap (evidence figure for the redundancy step)
fig, ax = plt.subplots(figsize=(11, 9), constrained_layout=True)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            annot_kws={"size": 7}, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Graph 3. Correlation Matrix - Redundancy Check")
fig.savefig("figures/fig3_correlation_heatmap.png", dpi=160)

# (b) VIF: regress each feature on ALL other features; R^2 near 1 means
# the feature is (almost) perfectly predictable from the others.
def variance_inflation_factors(X: pd.DataFrame) -> pd.Series:
    vifs = {}
    for col in X.columns:
        others = X.drop(columns=[col])
        r2 = LinearRegression().fit(others, X[col]).score(others, X[col])
        vifs[col] = np.inf if r2 >= 0.9999 else 1.0 / (1.0 - r2)
    return pd.Series(vifs).sort_values(ascending=False)

vif = variance_inflation_factors(df[num_features])
print("\n(b) Variance Inflation Factors (VIF > 10 = redundant):")
print(vif.round(2).to_string())

# (c) exact-formula verification: a feature that is an EXACT function of
# other features adds zero new information. We test the two classic
# suspects directly - a multiplicative relation (Flow) and a circular one
# (Sin/Cos) that linear checks (a) and (b) cannot fully expose.
print("\n(c) Exact-formula verification (is a column derived from others?)")
to_drop = []

err_flow = (df["Traffic_Flow_Rate"]
            - df["Vehicle_Density"] * df["Average_Speed"] / 10).abs().max()
if err_flow < 1e-6:
    print(f"  Traffic_Flow_Rate == Density x Speed / 10   "
          f"(max deviation = {err_flow:.1e})  -> DERIVED, drop")
    to_drop.append("Traffic_Flow_Rate")

ang = 2 * np.pi * df["Hour_of_Day"] / 24
err_cyc = max((df["Sin_Time"] - np.sin(ang)).abs().max(),
              (df["Cos_Time"] - np.cos(ang)).abs().max())
if err_cyc < 1e-6:
    print(f"  Sin_Time/Cos_Time  == sin/cos(2*pi*Hour/24) "
          f"(max deviation = {err_cyc:.1e})  -> DERIVED, drop "
          f"(keep the interpretable Hour_of_Day)")
    to_drop += ["Sin_Time", "Cos_Time"]
if not to_drop:
    print("  -> no exact duplicate columns found")

if to_drop:
    df = df.drop(columns=to_drop)
    print(f"Dropped redundant columns: {to_drop}")
    vif_after = variance_inflation_factors(
        df.select_dtypes(include="number").drop(columns=[TARGET], errors="ignore"))
    print("VIF after removal (all should be < 10):")
    print(vif_after.round(2).to_string())

# --- 2.5 OUTLIER DETECTION (IQR method) -----------------------------------
# Outliers = rare but POSSIBLE values far from the bulk of the data.
# We cap them at the IQR fences instead of deleting rows, so the 4,000
# records are preserved and the extreme values cannot distort scaling.
print("\n[2.5] OUTLIER DETECTION (IQR method)")
continuous = ["Vehicle_Density", "Average_Speed", "Temperature", "Visibility",
              "Signal_Strength", "Latency", "Packet_Loss"]
for col in continuous:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[col] < lower) | (df[col] > upper)).sum())
    if n_out > 0:
        df[col] = df[col].clip(lower, upper)
    print(f"  {col:<18} fences [{lower:8.2f}, {upper:8.2f}]  outliers capped: {n_out}")

# Graph 4: boxplots used for outlier detection
fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
for ax, col in zip(axes.flat, continuous):
    ax.boxplot(df[col], vert=True)
    ax.set_title(col, fontsize=9)
axes.flat[-1].axis("off")
fig.suptitle("Graph 4. Boxplots for Outlier Detection (IQR fences)")
fig.savefig("figures/fig4_boxplots_outliers.png", dpi=160)
print(f"\nRows after cleaning: {len(df)} (all records preserved)")

# ---------------------------------------------------------------------
# STEP 3: PREPROCESSING
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 3: PREPROCESSING (encoding, split, scaling)")
print("=" * 70)

# --- 3.1 CATEGORICAL ENCODING --------------------------------------------
# (a) Target: congestion has a natural ORDER (Low < Medium < High), so the
#     three classes are mapped to 0/1/2 (ordinal label encoding).
#     (sklearn LabelEncoder would also work, but its alphabetical order
#     High=0/Low=1/Medium=2 hides this natural ordering.)
# (b) Nominal inputs (Weather_Condition, Day_of_Week) have NO order, so they
#     are one-hot encoded with drop_first=True to avoid the dummy-variable
#     trap (perfect multicollinearity among dummies).
print("\n[3.1] CATEGORICAL ENCODING")
target_map = {"Low": 0, "Medium": 1, "High": 2}
y = df[TARGET].map(target_map)
class_names = ["Low", "Medium", "High"]
print("Target encoded ordinally:", target_map)

X = df.drop(columns=[TARGET])
X = pd.get_dummies(X, columns=["Weather_Condition", "Day_of_Week"],
                   drop_first=True, dtype=int)
print(f"Feature matrix after one-hot encoding: {X.shape[1]} features")
print(f"Encoded feature names: {list(X.columns)}")
# NOTE: one-hot is applied before the split because the category sets
# (3 weather types, 7 days) are closed and known - no unseen category can
# appear. In production you would use sklearn OneHotEncoder inside a
# Pipeline, fitted on the training set only.

# --- 3.2 TRAIN/TEST SPLIT --------------------------------------------------
# 80/20 split, stratified on the target so that every class keeps the same
# proportion in train and test - essential because the classes are imbalanced.
print("\n[3.2] TRAIN/TEST SPLIT (80/20, stratified)")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")
print("Class proportions preserved:", np.bincount(y_train) / len(y_train))

# --- 3.3 SCALING ------------------------------------------------------------
# StandardScaler standardises each feature to mean 0 / std 1.
# CRITICAL: fit ONLY on the training set, then apply the SAME fitted
# scaler to the test set. Fitting on all data would leak test-set
# information into training = data leakage = overly optimistic results.
print("\n[3.3] SCALING (StandardScaler, fit on train only)")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # learn mean/std from TRAIN
X_test_s = scaler.transform(X_test)         # apply train's mean/std to TEST
print(f"Train means after scaling ~ 0: {X_train_s.mean():.4f}")
print(f"Train stds  after scaling ~ 1: {X_train_s.std():.4f}")

# ---------------------------------------------------------------------
# STEP 4: CLASSIFICATION MODEL DEVELOPMENT
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 4: CLASSIFICATION MODEL DEVELOPMENT (5 models)")
print("=" * 70)

models = {
    # Linear baseline: finds straight-line boundaries between classes.
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    # Single tree; depth is limited to keep the tree general (anti-overfitting).
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
    # Ensemble of 300 trees on random samples/features -> strong and stable.
    "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                            random_state=RANDOM_STATE),
    # k-Nearest Neighbors: a point is classified by its 15 closest neighbours.
    "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
    # Support Vector Machine with RBF kernel: flexible non-linear boundaries.
    "SVM (RBF)": SVC(kernel="rbf", random_state=RANDOM_STATE),
}

trained, train_times = {}, {}
for name, model in models.items():
    t0 = time.perf_counter()
    model.fit(X_train_s, y_train)
    train_times[name] = time.perf_counter() - t0
    trained[name] = model
    print(f"Trained {name:<20} in {train_times[name]:.2f} s")

# ---------------------------------------------------------------------
# STEP 5: MODEL EVALUATION
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 5: MODEL EVALUATION")
print("=" * 70)

results = []
predictions = {}
for name, model in trained.items():
    y_pred = model.predict(X_test_s)
    predictions[name] = y_pred
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision (macro)": precision_score(y_test, y_pred, average="macro"),
        "Recall (macro)": recall_score(y_test, y_pred, average="macro"),
        "F1 (macro)": f1_score(y_test, y_pred, average="macro"),
        "Train time (s)": round(train_times[name], 3),
    })
    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=3))

# Why macro averages? The 'High' class is only ~10% of the data, so plain
# accuracy can hide a model that ignores it. Macro precision/recall/F1 give
# every class equal weight, exposing weaknesses on the minority class.
results_df = pd.DataFrame(results).sort_values("F1 (macro)", ascending=False)
print("=" * 70)
print(results_df.round(4).to_string(index=False))

# ---------------------------------------------------------------------
# STEP 6: GRAPHS (evaluation figures)
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 6: GRAPHS")
print("=" * 70)

# --- Graph 5: confusion matrices of all five models -----------------------
fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), constrained_layout=True)
for ax, name in zip(axes.flat, trained):
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions[name], display_labels=class_names,
        cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(name, fontsize=10)
axes.flat[-1].axis("off")
fig.suptitle("Graph 5. Confusion Matrices (rows = actual, columns = predicted)")
fig.savefig("figures/fig5_confusion_matrices.png", dpi=160)

# --- Graph 6: model comparison bar chart ----------------------------------
fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
xpos = np.arange(len(results_df))
w = 0.38
b1 = ax.bar(xpos - w / 2, results_df["Accuracy"], w, label="Accuracy", color="#455a64")
b2 = ax.bar(xpos + w / 2, results_df["F1 (macro)"], w, label="F1 (macro)", color="#ef6c00")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                f"{b.get_height():.3f}", ha="center", fontsize=8)
ax.set_xticks(xpos, results_df["Model"], fontsize=9)
ax.set_ylim(0, 1.1)
ax.set_ylabel("Score")
ax.set_title("Graph 6. Model Comparison on the Held-Out Test Set")
ax.legend()
fig.savefig("figures/fig6_model_comparison.png", dpi=160)

# --- Graph 7: Random Forest feature importance -----------------------------
rf_importance = pd.Series(trained["Random Forest"].feature_importances_,
                          index=X.columns).sort_values()
fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
ax.barh(rf_importance.index, rf_importance.values, color="#00695c")
ax.set_title("Graph 7. Random Forest Feature Importance")
ax.set_xlabel("Importance (mean decrease in impurity)")
fig.savefig("figures/fig7_feature_importance.png", dpi=160)
print("Saved: fig5_confusion_matrices.png, fig6_model_comparison.png,"
      " fig7_feature_importance.png")

# ---------------------------------------------------------------------
# STEP 7: RESULTS
# ---------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 7: RESULTS")
print("=" * 70)

# Pick the best model. If several models tie on F1, prefer Random Forest:
# an ensemble is more robust than a single tree and provides feature
# importances - a deliberate, explainable design decision.
best_f1 = results_df["F1 (macro)"].max()
tied_models = results_df[results_df["F1 (macro)"] >= best_f1 - 1e-12]["Model"].tolist()
if len(tied_models) > 1:
    print(f"Models tied on F1 (macro) = {best_f1:.4f}: {tied_models}")
if "Random Forest" in tied_models:
    best_name = "Random Forest"
else:
    best_name = tied_models[0]
best_row = results_df[results_df["Model"] == best_name].iloc[0]
print(f"BEST MODEL: {best_name}")
print(f"  Accuracy      = {best_row['Accuracy']:.4f}")
print(f"  F1 (macro)    = {best_row['F1 (macro)']:.4f}")
print(f"  Interpretation: the model classifies traffic congestion level")
print(f"  (Low/Medium/High) on unseen records with ~{best_row['Accuracy']*100:.1f}%")
print(f"  accuracy, using vehicle-volume and road-capacity features.")
print(f"  Note: a near-perfect score is possible here because the dataset")
print(f"  follows a clear, deterministic congestion pattern, which the")
print(f"  tree-based models recover exactly (see the rules printed below).")

# Interpretability evidence: the decision rules the Decision Tree learned.
# Thresholds are in SCALED units (z-scores); converting them back to real
# units shows the model found the traffic-engineering logic on its own:
# low volume -> Low; high volume + low speed -> High; otherwise Medium.
print("\n--- Decision rules learned by the Decision Tree (scaled units) ---")
print(export_text(trained["Decision Tree"],
                  feature_names=list(X.columns), max_depth=4))

# Save the results table, the cleaned dataset, and the winning model +
# fitted scaler (these artifacts are what a deployment app would load).
results_df.to_csv("model_results.csv", index=False)
df.to_csv("cleaned_traffic_data.csv", index=False)
joblib.dump(scaler, "artifacts/scaler.pkl")
joblib.dump(trained[best_name], "artifacts/best_model.pkl")
with open("artifacts/feature_columns.txt", "w") as f:
    f.write("\n".join(X.columns))
print("\nSaved: model_results.csv, cleaned_traffic_data.csv,"
      " artifacts/scaler.pkl, artifacts/best_model.pkl")
print("Pipeline finished successfully.")
