"""
=====================================================================
 TRAFFIC CONGESTION PREDICTION SYSTEM (Streamlit)
 Using Vehicle Volume and Road Capacity
=====================================================================
 Interactive front-end for the data mining final project.
 Loads the SAME dataset, repeats the SAME cleaning / preprocessing
 pipeline as traffic_congestion_project.py (same seed -> identical
 results), then lets the user predict congestion live.

 HOW TO RUN (in the folder that holds app.py and the CSV):
     pip install streamlit pandas numpy scikit-learn
     streamlit run app.py
 (opens automatically in your browser at http://localhost:8501)

 PAGES
   Manila live traffic (live_pages.py, needs a TomTom API key):
   1. Live Traffic Map - TomTom live speeds on sampled Manila roads.
   2. Route Finder     - live-traffic routes and alternatives.
   3. Forecast         - persistence baseline + TomTom estimates; our
                         own ML forecast is marked unavailable.
   Course data mining project:
   4. Congestion       - sliders + dropdown -> Low / Medium / High
      Classifier         with confidence, for any of the 5 models.
   5. Data Mining      - maps the 11 required items to the exact
      Pipeline           technique, dataset result and code location,
                         plus the live model comparison and the
                         figures produced by the pipeline script.

 The app trains the models itself at startup (~5 seconds, once),
 so there are no .pkl files to break and no paths to edit.
=====================================================================
"""

import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------
# CONFIGURATION (mirrors traffic_congestion_project.py exactly)
# ---------------------------------------------------------------------
RANDOM_STATE = 42
TARGET = "Traffic_Condition"
CSV_NAME = "Traffic_Flow_Dataset.csv"
CLASS_NAMES = ["Low", "Medium", "High"]
CLASS_COLORS = {"Low": "#15803D", "Medium": "#B45309", "High": "#B91C1C"}
PEAK_HOURS = {7, 8, 9, 10, 17, 18, 19, 20}   # verified deterministic in EDA

# ---------------------------------------------------------------------
# DESIGN TOKENS (presentation only)
# Direction: Minimalism / Swiss style for a data dashboard - neutral
# surfaces, 1px borders, one blue primary, no gradients or emoji icons.
# Type: Fira Sans for text, Fira Code (tabular) for numbers and code.
# ---------------------------------------------------------------------
NAVY = "#1E3A8A"         # foreground / headings
BLUE = "#1E40AF"         # primary action, active state, focus ring
BLUE_SOFT = "#3B82F6"    # secondary
INK = "#0F172A"          # body text
MUTED = "#475569"        # secondary text (>= 4.5:1 on white)
LINE = "#E2E8F0"         # borders / dividers
SURFACE = "#FFFFFF"
CANVAS = "#F8FAFC"
SUBTLE = "#F1F5F9"
CLASS_TINTS = {"Low": "#F0FDF4", "Medium": "#FFFBEB", "High": "#FEF2F2"}
METRIC_COLORS = ["#1E3A8A", "#1E40AF", "#3B82F6", "#93C5FD"]

st.set_page_config(page_title="Traffic Congestion Prediction System",
                   page_icon=None, layout="wide",
                   initial_sidebar_state="auto")


def html_block(markup):
    """Collapse an HTML snippet onto clean lines so Markdown never turns
    indented lines into code blocks or blank lines into paragraph breaks."""
    return "\n".join(line.strip() for line in markup.strip().splitlines()
                     if line.strip())


st.markdown(html_block(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');
:root {{
  --primary: {BLUE}; --fg: {NAVY}; --ink: {INK}; --muted: {MUTED};
  --line: {LINE}; --surface: {SURFACE}; --canvas: {CANVAS}; --subtle: {SUBTLE};
  --mono: 'Fira Code', ui-monospace, 'Cascadia Mono', Consolas, monospace;
  --sans: 'Fira Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --radius: 6px; --ease: 200ms ease;
}}
html, body, .stApp, .stMarkdown, button, input, textarea, select,
[data-testid="stWidgetLabel"] p {{ font-family: var(--sans); }}
.stApp {{ background: var(--canvas); color: var(--ink); }}
.block-container {{ padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1280px; }}
h1, h2, h3, h4 {{ color: var(--fg); font-family: var(--sans); letter-spacing: -0.01em; }}
[data-testid="stWidgetLabel"] p {{ font-size: .875rem; font-weight: 500; color: var(--ink); }}
[data-testid="stCaptionContainer"] p {{ color: var(--muted); }}
.mono, code {{ font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: .92em; }}
/* ---- sidebar: plain text navigation, active item = left rule ---- */
[data-testid="stSidebar"] {{ background: var(--surface); border-right: 1px solid var(--line); }}
[data-testid="stSidebar"] hr {{ margin: 1rem 0; border-color: var(--line); }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 2px; width: 100%; }}
[data-testid="stSidebar"] [data-testid="stRadio"],
[data-testid="stSidebar"] [data-testid="stRadio"] > div,
[data-testid="stSidebar"] [role="radiogroup"] > div {{ width: 100%; max-width: 100%; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
  display: flex; width: 100%; box-sizing: border-box; min-height: 40px; align-items: center;
  margin: 0; padding: 8px 12px; border-left: 2px solid transparent;
  border-radius: 0 var(--radius) var(--radius) 0; cursor: pointer;
  transition: background var(--ease), border-color var(--ease);
}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{ background: var(--subtle); }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"],
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) {{
  background: #EFF6FF; border-left-color: var(--primary);
}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:has(input:checked) p {{
  color: var(--primary); font-weight: 600;
}}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{ font-size: .925rem; color: var(--ink); }}
/* ---- primary button: solid, no gradient, no movement ---- */
.stButton > button, [data-testid="stFormSubmitButton"] button {{
  background: var(--primary); color: #FFFFFF; border: 1px solid var(--primary);
  border-radius: var(--radius); min-height: 44px; font-weight: 600; cursor: pointer;
  transition: background var(--ease), border-color var(--ease);
}}
.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover {{
  background: {NAVY}; border-color: {NAVY}; color: #FFFFFF;
}}
.stButton > button p, [data-testid="stFormSubmitButton"] button p {{ color: #FFFFFF; font-size: .95rem; }}
.stButton > button:disabled {{ background: #E2E8F0; border-color: #E2E8F0; cursor: not-allowed; }}
.stButton > button:disabled p {{ color: #64748B; }}
button:focus-visible, [role="tab"]:focus-visible, label:has(input:focus-visible) {{
  outline: 2px solid var(--primary); outline-offset: 2px;
}}
/* ---- surfaces ---- */
[data-testid="stForm"] {{
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 1.25rem 1.25rem 1rem 1.25rem;
}}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: var(--radius); }}
div[data-testid="stExpander"] details {{
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
}}
[data-testid="stDataFrame"] {{ border: 1px solid var(--line); border-radius: var(--radius); }}
.stTabs [role="tablist"] {{ gap: 4px; border-bottom: 1px solid var(--line); }}
.stTabs [role="tab"] {{ padding: 8px 14px; cursor: pointer; }}
.stTabs [role="tab"] p {{ font-weight: 500; font-size: .925rem; color: var(--muted); }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: var(--fg); font-weight: 600; }}
/* ---- page header ---- */
.page-head {{ border-bottom: 1px solid var(--line); padding-bottom: 16px; margin-bottom: 20px; }}
.page-head .crumb {{ font-size: .8rem; color: var(--muted); margin-bottom: 4px; }}
.page-head h1 {{ font-size: 1.75rem; font-weight: 700; margin: 0; padding: 0; line-height: 1.25; }}
.page-head p {{ font-size: .95rem; color: var(--muted); margin: 6px 0 0 0; max-width: 72ch; line-height: 1.5; }}
/* ---- KPI strip: one bordered row divided by rules ---- */
.kpis {{
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
  margin-bottom: 24px;
}}
.kpis > div {{ padding: 14px 18px; border-left: 1px solid var(--line); min-width: 0; }}
.kpis > div:first-child {{ border-left: none; }}
.kpis .k {{ font-size: .8rem; color: var(--muted); }}
.kpis .v {{ font-size: 1.35rem; font-weight: 600; color: var(--fg); margin-top: 2px;
           white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.kpis .v.mono {{ font-size: 1.3rem; }}
.kpis .s {{ font-size: .8rem; color: var(--muted); margin-top: 2px; }}
/* ---- small section heading ---- */
.sec {{ font-size: .95rem; font-weight: 600; color: var(--fg); margin: 4px 0 6px 0;
        padding-bottom: 6px; border-bottom: 1px solid var(--line); display: flex;
        justify-content: space-between; align-items: baseline; gap: 12px; }}
.sec span {{ font-size: .8rem; font-weight: 400; color: var(--muted); }}
.sub-head {{ font-size: 1.1rem; font-weight: 600; color: var(--fg); margin: 6px 0 2px 0; }}
.sub-note {{ font-size: .875rem; color: var(--muted); margin-bottom: 14px; }}
/* ---- result panel ---- */
.panel {{ background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); }}
.panel + .panel {{ margin-top: 12px; }}
.panel .ph {{ padding: 10px 16px; border-bottom: 1px solid var(--line); font-size: .85rem;
             color: var(--muted); display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }}
.panel .ph b {{ color: var(--ink); font-weight: 600; }}
.panel .pb {{ padding: 16px; }}
.verdict {{ display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; }}
.verdict .cls {{ font-size: 2.25rem; font-weight: 700; line-height: 1.1; }}
.verdict .conf {{ font-size: .9rem; color: var(--muted); }}
.verdict .conf b {{ font-family: var(--mono); color: var(--ink); font-weight: 600; }}
.scale {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; margin-top: 14px; }}
.scale div {{ height: 6px; background: var(--line); border-radius: 1px; }}
.scale-l {{ display: grid; grid-template-columns: repeat(3, 1fr); font-size: .75rem; color: var(--muted); margin-top: 4px; }}
.scale-l span:nth-child(2) {{ text-align: center; }} .scale-l span:nth-child(3) {{ text-align: right; }}
.prob {{ display: grid; grid-template-columns: 70px 1fr 64px; align-items: center; gap: 12px; padding: 7px 0; }}
.prob + .prob {{ border-top: 1px solid var(--subtle); }}
.prob .n {{ font-size: .9rem; color: var(--ink); }}
.prob .t {{ height: 8px; background: var(--subtle); border-radius: 1px; overflow: hidden; }}
.prob .t div {{ height: 8px; }}
.prob .p {{ font-family: var(--mono); font-size: .875rem; text-align: right; color: var(--ink); }}
.note {{ border-left: 2px solid var(--primary); padding: 2px 0 2px 12px; margin-top: 14px;
         font-size: .925rem; line-height: 1.55; color: var(--ink); }}
.empty {{ border: 1px dashed #CBD5E1; border-radius: var(--radius); padding: 28px 20px;
          color: var(--muted); font-size: .925rem; line-height: 1.55; background: var(--surface); }}
.empty b {{ color: var(--ink); }}
/* ---- pipeline table ---- */
.ptable {{ background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); margin-bottom: 20px; }}
.ptable .grp {{ padding: 10px 16px; background: var(--subtle); border-bottom: 1px solid var(--line);
               font-size: .8rem; font-weight: 600; color: var(--muted); letter-spacing: .02em; }}
.ptable .row {{ display: grid; grid-template-columns: 40px minmax(160px, 1.1fr) minmax(0, 2.6fr) 150px;
               gap: 16px; padding: 14px 16px; border-bottom: 1px solid var(--line); }}
.ptable .row:last-child {{ border-bottom: none; }}
.ptable .no {{ font-family: var(--mono); color: var(--muted); font-size: .9rem; }}
.ptable .ti {{ font-weight: 600; color: var(--fg); font-size: .95rem; }}
.ptable .te {{ font-size: .9rem; color: var(--ink); line-height: 1.5; }}
.ptable .re {{ font-size: .875rem; color: var(--muted); margin-top: 6px; line-height: 1.5; }}
.ptable .re b {{ color: var(--ink); font-weight: 600; }}
.ptable .wh {{ font-family: var(--mono); font-size: .8rem; color: var(--primary); text-align: right; }}
.callout {{ background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: var(--radius);
            padding: 12px 16px; font-size: .925rem; line-height: 1.55; color: var(--ink); margin: 14px 0 20px 0; }}
.figcap {{ font-size: .85rem; color: var(--muted); margin: 6px 0 0 0; line-height: 1.45; }}
.figcap b {{ color: var(--ink); font-weight: 600; }}
.side-title {{ font-size: 1rem; font-weight: 700; color: var(--fg); line-height: 1.3; }}
.side-sub {{ font-size: .825rem; color: var(--muted); margin-top: 2px; }}
.side-label {{ font-size: .8rem; font-weight: 600; color: var(--muted); margin-bottom: 4px; }}
.status {{ font-size: .825rem; color: var(--muted); line-height: 1.5; }}
.status .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #15803D; margin-right: 6px; }}
/* ---- responsive ---- */
@media (max-width: 1100px) {{
  .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .kpis > div:nth-child(3) {{ border-left: none; }}
  .kpis > div:nth-child(n+3) {{ border-top: 1px solid var(--line); }}
  .ptable .row {{ grid-template-columns: 40px minmax(0, 1fr); }}
  .ptable .row .te-wrap, .ptable .row .wh {{ grid-column: 2; text-align: left; }}
}}
@media (max-width: 640px) {{
  .block-container {{ padding: 4rem 1rem 2rem 1rem; }}
  .page-head h1 {{ font-size: 1.4rem; }}
  .kpis .v {{ font-size: 1.05rem; }}
  .kpis > div {{ padding: 12px; }}
  .verdict .cls {{ font-size: 1.9rem; }}
}}
@media (prefers-reduced-motion: reduce) {{
  * {{ transition: none !important; animation: none !important; }}
}}
</style>
"""), unsafe_allow_html=True)


# ---------------------------------------------------------------------
# DATA LOCATION (same auto-finder as the pipeline script)
# ---------------------------------------------------------------------
def find_csv(name=CSV_NAME):
    """Search common locations so no path ever has to be edited."""
    here = os.path.dirname(os.path.abspath(__file__))
    home = os.path.expanduser("~")
    search_dirs = [
        here, os.getcwd(),
        os.path.join(home, "Downloads"),
        os.path.join(home, "Desktop"),
        os.path.join(home, "Documents"),
    ]
    for d in search_dirs:                                   # 1) direct hit
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    for d in [here, os.getcwd(), os.path.join(home, "Downloads")]:
        hits = glob.glob(os.path.join(d, "**", name), recursive=True)
        if hits:                                            # 2) any subfolder
            return os.path.abspath(hits[0])
    csvs = glob.glob(os.path.join(here, "*.csv"))           # 3) any CSV nearby
    return os.path.abspath(csvs[0]) if csvs else None


# ---------------------------------------------------------------------
# TRAINING PIPELINE (identical logic to the main script, STEP 1-5)
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Preparing the system: cleaning the data and "
                                "training the 5 models (about 5 seconds)...")
def train_system():
    t0 = time.perf_counter()
    path = find_csv()
    if path is None:
        return None
    df = pd.read_csv(path)

    # --- STEP 2.1 missing data (numeric -> median, categorical -> mode) ---
    if df.isnull().sum().sum() > 0:
        num = df.select_dtypes(include="number").columns
        cat = df.select_dtypes(include="object").columns.drop(TARGET)
        df[num] = df[num].fillna(df[num].median())
        for c in cat:
            df[c] = df[c].fillna(df[c].mode().iloc[0])

    # --- STEP 2.2 duplicates ---
    df = df.drop_duplicates().reset_index(drop=True)

    # --- STEP 2.3 noise: impossible values replaced by the median ---
    DOMAIN_RULES = {"Vehicle_Density": (0, np.inf), "Average_Speed": (0, 250),
                    "Traffic_Flow_Rate": (0, np.inf), "Temperature": (-50, 60),
                    "Visibility": (0, np.inf), "Signal_Strength": (0, 100),
                    "Latency": (0, np.inf), "Packet_Loss": (0, 100),
                    "Hour_of_Day": (0, 23), "Is_Peak_Hour": (0, 1),
                    "Sin_Time": (-1, 1), "Cos_Time": (-1, 1)}
    for col, (lo, hi) in DOMAIN_RULES.items():
        bad = ~df[col].between(lo, hi)
        if bad.any():
            df.loc[bad, col] = df[col].median()

    # --- STEP 2.4 redundancy: drop columns proven to be derived ---
    df = df.drop(columns=["Traffic_Flow_Rate", "Sin_Time", "Cos_Time"])

    # --- STEP 2.5 outliers: IQR capping (rows preserved) ---
    continuous = ["Vehicle_Density", "Average_Speed", "Temperature",
                  "Visibility", "Signal_Strength", "Latency", "Packet_Loss"]
    fences = {}
    for col in continuous:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        fences[col] = (round(float(lo), 1), round(float(hi), 1))
        df[col] = df[col].clip(lo, hi)

    # --- STEP 3.1 encoding: ordinal target + one-hot nominal inputs ---
    y = df[TARGET].map({"Low": 0, "Medium": 1, "High": 2})
    X = pd.get_dummies(df.drop(columns=[TARGET]),
                       columns=["Weather_Condition", "Day_of_Week"],
                       drop_first=True, dtype=int)
    feature_cols = list(X.columns)

    # --- STEP 3.2 stratified 80/20 split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

    # --- STEP 3.3 scaling: fit on TRAIN only (no data leakage) ---
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # --- STEP 4 the 5 classifiers (same hyper-parameters as the report;
    #     SVM gets probability=True so the app can show confidence) ---
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000,
                                                  random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6,
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                random_state=RANDOM_STATE),
        "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
        "SVM (RBF)": SVC(kernel="rbf", probability=True,
                         random_state=RANDOM_STATE),
    }
    trained = {}
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        trained[name] = model

    # --- STEP 5 evaluation on the held-out test set ---
    rows = []
    for name, model in trained.items():
        y_pred = model.predict(X_test_s)
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_test, y_pred),
                     "Precision (macro)": precision_score(y_test, y_pred,
                                                          average="macro"),
                     "Recall (macro)": recall_score(y_test, y_pred,
                                                    average="macro"),
                     "F1 (macro)": f1_score(y_test, y_pred, average="macro")})
    results_df = pd.DataFrame(rows).sort_values("F1 (macro)",
                                                ascending=False).reset_index(drop=True)

    best_f1 = results_df["F1 (macro)"].max()
    tied = results_df[results_df["F1 (macro)"] >= best_f1 - 1e-12]["Model"].tolist()
    best_name = "Random Forest" if "Random Forest" in tied else tied[0]
    return {"path": path, "rows": len(df), "models": trained, "scaler": scaler,
            "feature_cols": feature_cols, "results": results_df,
            "fences": fences, "best": best_name,
            "train_secs": time.perf_counter() - t0}


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def build_feature_vector(density, speed, weather, temp, vis, signal,
                         latency, loss, hour, day, feature_cols):
    """Turn the user's inputs into the exact 17-column feature vector
    the models expect (one-hot encoding done here, deterministically)."""
    row = {
        "Vehicle_Density": int(density), "Average_Speed": float(speed),
        "Temperature": float(temp), "Visibility": float(vis),
        "Signal_Strength": float(signal), "Latency": float(latency),
        "Packet_Loss": float(loss), "Hour_of_Day": int(hour),
        "Is_Peak_Hour": 1 if hour in PEAK_HOURS else 0,
        "Weather_Condition_Foggy": 1 if weather == "Foggy" else 0,
        "Weather_Condition_Rainy": 1 if weather == "Rainy" else 0,
        "Day_of_Week_Mon": 1 if day == "Mon" else 0,
        "Day_of_Week_Tue": 1 if day == "Tue" else 0,
        "Day_of_Week_Wed": 1 if day == "Wed" else 0,
        "Day_of_Week_Thu": 1 if day == "Thu" else 0,
        "Day_of_Week_Sat": 1 if day == "Sat" else 0,
        "Day_of_Week_Sun": 1 if day == "Sun" else 0,
    }
    return pd.DataFrame([row]).reindex(columns=feature_cols, fill_value=0)


def page_header_html(crumb, title, subtitle):
    """Plain page header: breadcrumb, title, one-line description, rule."""
    return html_block(f"""
    <div class="page-head">
      <div class="crumb">{crumb}</div>
      <h1>{title}</h1>
      <p>{subtitle}</p>
    </div>""")


def kpi_row_html(items):
    """One bordered strip of key figures; items = [(label, value, sub, mono)]."""
    cells = "".join(
        f'<div><div class="k">{label}</div>'
        f'<div class="v{" mono" if mono else ""}" title="{value}">{value}</div>'
        f'<div class="s">{sub}</div></div>'
        for label, value, sub, mono in items)
    return f'<div class="kpis">{cells}</div>'


def section_html(text, hint=""):
    hint_html = f"<span>{hint}</span>" if hint else ""
    return f'<div class="sec">{text}{hint_html}</div>'


def result_card_html(pred_name, confidence, model_name):
    color = CLASS_COLORS[pred_name]
    level = CLASS_NAMES.index(pred_name) + 1
    scale = "".join(
        f'<div style="background:{CLASS_COLORS[n]};"></div>' if i < level
        else "<div></div>" for i, n in enumerate(CLASS_NAMES))
    return html_block(f"""
    <div class="panel" style="border-top:3px solid {color};">
      <div class="ph"><span>Predicted congestion level</span><span>Model: <b>{model_name}</b></span></div>
      <div class="pb">
        <div class="verdict">
          <div class="cls" style="color:{color};">{pred_name}</div>
          <div class="conf">Model confidence <b>{confidence*100:.1f}%</b></div>
        </div>
        <div class="scale" aria-hidden="true">{scale}</div>
        <div class="scale-l" aria-hidden="true"><span>Low</span><span>Medium</span><span>High</span></div>
      </div>
    </div>""")


def prob_bars_html(probs):
    """Per-class probability bars (pure HTML, no extra dependencies)."""
    rows = "".join(
        f'<div class="prob"><div class="n">{name}</div>'
        f'<div class="t" role="img" aria-label="{name}: {p*100:.1f} percent">'
        f'<div style="width:{p*100:.1f}%;background:{CLASS_COLORS[name]};"></div></div>'
        f'<div class="p">{p*100:.1f}%</div></div>'
        for name, p in probs)
    return (f'<div class="panel"><div class="ph"><span>Predicted probability per '
            f'class</span></div><div class="pb" style="padding-top:6px;'
            f'padding-bottom:6px;">{rows}</div></div>')


def interpretation_text(pred_name, density, speed, hour, weather, day):
    peak = "peak hour (7-10 AM / 5-8 PM)" if hour in PEAK_HOURS else "off-peak hour"
    txt = {"Low": "Free-flowing conditions. Vehicle density is low relative to "
                  "road capacity, so average speed stays high and the models "
                  "assign this pattern to the Low class.",
           "Medium": "Moderate conditions. Vehicle volume and average speed are "
                     "balanced against road capacity - traffic is moving but "
                     "starting to build up.",
           "High": "Heavy congestion. High vehicle density combined with reduced "
                   "average speed matches the High-congestion pattern learned "
                   "from the dataset."}[pred_name]
    return (f"Input summary: {density} vehicles, {speed:.0f} km/h average speed, "
            f"{weather.lower()} weather, {day}, {hour}:00 ({peak}). {txt}")


def interpretation_card_html(text):
    return f'<div class="note">{text}</div>'


def placeholder_card_html():
    return html_block("""
    <div class="empty">
      <b>No prediction yet.</b><br>
      Set the road conditions on the left and press <b>Predict Congestion
      Level</b>. The result shows the predicted congestion level, the
      confidence and the probability of every class.
    </div>""")


def model_comparison_chart(results):
    """Grouped horizontal bar chart of the four test-set metrics per model
    (draws the numbers already in results_df; nothing is recomputed)."""
    import altair as alt
    long_df = results.melt(id_vars="Model", var_name="Metric", value_name="Score")
    metric_order = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
    model_order = results["Model"].tolist()
    base = alt.Chart(long_df).encode(
        y=alt.Y("Model:N", sort=model_order, title=None,
                axis=alt.Axis(labelFontSize=13, labelColor=INK, labelLimit=200,
                              ticks=False, domain=False, labelPadding=8)),
        yOffset=alt.YOffset("Metric:N", sort=metric_order),
        x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1.08]),
                title="Score on 800 held-out test rows",
                axis=alt.Axis(format=".1f", grid=True, gridColor=LINE,
                              domainColor=LINE, tickColor=LINE,
                              labelColor=MUTED, titleColor=MUTED,
                              titleFontWeight="normal",
                              values=[0, 0.2, 0.4, 0.6, 0.8, 1.0])),
        color=alt.Color("Metric:N", sort=metric_order,
                        scale=alt.Scale(domain=metric_order, range=METRIC_COLORS),
                        legend=alt.Legend(orient="top", title=None, labelFontSize=12,
                                          labelColor=INK, symbolType="square")),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("Metric:N"),
                 alt.Tooltip("Score:Q", format=".4f")])
    bars = base.mark_bar(height=alt.RelativeBandSize(0.85))
    labels = base.mark_text(align="left", dx=4, fontSize=10, font="Fira Code").encode(
        text=alt.Text("Score:Q", format=".3f"), color=alt.value(MUTED))
    return ((bars + labels)
            .properties(height=alt.Step(16))
            .configure_view(strokeWidth=0)
            .configure(background="transparent", font="Fira Sans"))


FIGURE_CAPTIONS = {
    "fig1_class_distribution": ("Class distribution",
                                "Balance of the Low / Medium / High target classes."),
    "fig2_eda_scatter": ("Speed vs. density",
                         "Exploratory view of the volume-speed congestion pattern."),
    "fig3_correlation_heatmap": ("Correlation heatmap",
                                 "Pairwise correlations used in the redundancy check."),
    "fig4_boxplots_outliers": ("Boxplots and outliers",
                               "Continuous features with their IQR fences."),
    "fig5_confusion_matrices": ("Confusion matrices",
                                "Test-set predictions against true classes, per model."),
    "fig6_model_comparison": ("Model comparison",
                              "Evaluation metrics of the 5 classifiers."),
    "fig7_feature_importance": ("Feature importance",
                                "Random Forest feature importances."),
}


def find_figures():
    """Locate the PNG figures saved by the pipeline script (STEP 6)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in [os.path.join(here, "figures"), os.path.join(os.getcwd(), "figures")]:
        files = sorted(glob.glob(os.path.join(d, "fig*.png")))
        if files:
            return files
    return []


# ---------------------------------------------------------------------
# LOAD SYSTEM
# ---------------------------------------------------------------------
sys_bundle = train_system()
if sys_bundle is None:
    st.error(f"'{CSV_NAME}' was not found. Put the CSV in the same folder as "
             "app.py and reload this page.")
    st.stop()

results_df = sys_bundle["results"]
f1_by_model = dict(zip(results_df["Model"], results_df["F1 (macro)"]))

# ---------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="side-title">Traffic Congestion Prediction System</div>'
                '<div class="side-sub">Using Vehicle Volume and Road Capacity</div>',
                unsafe_allow_html=True)
    st.divider()

    st.markdown('<div class="side-label">Pages</div>', unsafe_allow_html=True)
    page = st.radio("Navigation", ["Live Traffic Map", "Route Finder",
                                   "Forecast", "Congestion Classifier",
                                   "Data Mining Pipeline"],
                    label_visibility="collapsed",
                    captions=["Manila, live", "Manila, live", "Manila",
                              "Course dataset", "Course dataset"])

    st.divider()
    st.markdown('<div class="side-label">Classifier model (course dataset)</div>',
                unsafe_allow_html=True)
    model_name = st.selectbox(
        "Classifier used for predictions",
        list(sys_bundle["models"].keys()),
        format_func=lambda n: f"{n}  (test F1 = {f1_by_model[n]:.3f})",
        index=list(sys_bundle["models"].keys()).index(sys_bundle["best"]))
    st.caption(f"Best model chosen by the pipeline: {sys_bundle['best']} "
               f"(highest F1 on 800 held-out test rows).")

    st.divider()
    st.markdown(f'<div class="status"><span class="dot"></span>System ready - '
                f'trained from {sys_bundle["rows"]:,} records in '
                f'{sys_bundle["train_secs"]:.1f} s.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# PAGES 1-3: MANILA LIVE TRAFFIC (live_pages.py)
# ---------------------------------------------------------------------
if page in ("Live Traffic Map", "Route Finder", "Forecast"):
    import live_pages
    {"Live Traffic Map": live_pages.render_live_map,
     "Route Finder": live_pages.render_route_finder,
     "Forecast": live_pages.render_forecast}[page](
        page_header_html, kpi_row_html, section_html)

# ---------------------------------------------------------------------
# PAGE 4: CONGESTION CLASSIFIER (course dataset)
# ---------------------------------------------------------------------
elif page == "Congestion Classifier":
    st.markdown(page_header_html(
        "Traffic Congestion Prediction System / Congestion Classifier",
        "Congestion Classifier (course dataset)",
        "Set the road, environment, network and time conditions on the left, "
        "then press <b>Predict Congestion Level</b>. The models are trained on "
        "the course dataset (no location or dates), so results describe that "
        "dataset, not live Manila traffic."), unsafe_allow_html=True)

    st.markdown(kpi_row_html([
        ("Dataset records", f"{sys_bundle['rows']:,}", "after cleaning", True),
        ("Active model", model_name, "selected in the sidebar", False),
        ("Active model test F1", f"{f1_by_model[model_name]:.3f}", "macro-averaged", True),
        ("Best model", sys_bundle["best"],
         f"test F1 = {f1_by_model[sys_bundle['best']]:.3f}", False),
    ]), unsafe_allow_html=True)

    col_in, col_out = st.columns([1.0, 1.0], gap="large")

    with col_in, st.form("input_form"):
        st.markdown(section_html("Road traffic", "volume and speed"),
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        density = c1.slider("Vehicle density (veh)", 10, 199, 105)
        speed = c2.slider("Average speed (km/h)", 20.0, 100.0, 60.0, 0.5)

        st.markdown(section_html("Environment", "weather and visibility"),
                    unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        weather = c3.selectbox("Weather condition", ["Clear", "Foggy", "Rainy"])
        temp = c4.slider("Temperature (C)", 15.0, 40.0, 27.0, 0.5)
        vis = st.slider("Visibility (m)", 50, 500, 278)

        st.markdown(section_html("Network quality", "IoT road sensors"),
                    unsafe_allow_html=True)
        c5, c6 = st.columns(2)
        signal = c5.slider("Signal strength (0-100)", 40.0, 100.0, 70.0, 0.5)
        latency = c5.slider("Latency (ms)", 10.0, 200.0, 105.0, 0.5)
        loss = c6.slider("Packet loss (%)", 0.0, 5.0, 2.5, 0.05)

        st.markdown(section_html("Time", "hour and day"), unsafe_allow_html=True)
        c7, c8 = st.columns(2)
        hour = c7.slider("Hour of day (0-23)", 0, 23, 8)
        day = c8.selectbox("Day of week",
                           ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        peak = hour in PEAK_HOURS
        st.caption(f"Peak-hour flag is set automatically from the hour: "
                   f"{'Yes (peak)' if peak else 'No (off-peak)'} "
                   f"- peak hours are 7-10 AM and 5-8 PM, derived from the dataset.")

        submitted = st.form_submit_button("Predict Congestion Level",
                                          width="stretch")

    with col_out:
        if submitted:
            model = sys_bundle["models"][model_name]
            scaler = sys_bundle["scaler"]
            x_row = build_feature_vector(density, speed, weather, temp, vis,
                                         signal, latency, loss, hour, day,
                                         sys_bundle["feature_cols"])
            x_scaled = pd.DataFrame(scaler.transform(x_row),
                                    columns=sys_bundle["feature_cols"])

            proba = model.predict_proba(x_scaled)[0]
            pred_idx = int(np.argmax(proba))
            pred_name = CLASS_NAMES[pred_idx]
            conf = float(proba[pred_idx])

            st.markdown(result_card_html(pred_name, conf, model_name),
                        unsafe_allow_html=True)
            st.markdown(prob_bars_html(list(zip(CLASS_NAMES, proba))),
                        unsafe_allow_html=True)
            st.markdown(interpretation_card_html(
                interpretation_text(pred_name, density, speed, hour,
                                    weather, day)), unsafe_allow_html=True)
            st.write("")

            with st.expander("Show the feature vector sent to the model "
                             "(after encoding and scaling)"):
                st.caption("This is what actually reaches the classifier: "
                           "categorical inputs are one-hot encoded, numeric "
                           "inputs are standardised by the scaler fitted on "
                           "the training set.")
                show = pd.DataFrame({
                    "Encoded feature": x_row.iloc[0].index,
                    "Value": x_row.iloc[0].values,
                    "After scaling": x_scaled.iloc[0].values})
                show["Value"] = show["Value"].astype(float).round(3)
                show["After scaling"] = show["After scaling"].astype(float).round(3)
                st.dataframe(show.set_index("Encoded feature"),
                             width="stretch", height=460,
                             column_config={
                                 "Value": st.column_config.NumberColumn(format="%.3f"),
                                 "After scaling": st.column_config.NumberColumn(format="%.3f")})
        else:
            st.markdown(placeholder_card_html(), unsafe_allow_html=True)

# ---------------------------------------------------------------------
# PAGE 5: DATA MINING PIPELINE (defense page)
# ---------------------------------------------------------------------
else:
    st.markdown(page_header_html(
        "Traffic Congestion Prediction System / Data Mining Pipeline",
        "Data Mining Pipeline",
        "How the 11 required items were implemented, with the verified result "
        "each step produced on the dataset (4,000 records, 15 columns)."),
        unsafe_allow_html=True)

    best_row = results_df.iloc[0]
    st.markdown(kpi_row_html([
        ("Records", f"{sys_bundle['rows']:,}", "used for modelling", True),
        ("Encoded features", f"{len(sys_bundle['feature_cols'])}",
         "after one-hot encoding", True),
        ("Train / test split", "80 / 20", "stratified, seed 42", True),
        ("Best model", sys_bundle["best"],
         f"F1 (macro) = {best_row['F1 (macro)']:.4f}", False),
    ]), unsafe_allow_html=True)

    pipeline_rows = [
        ("1. Missing data",
         "Checked every column; rule: numeric filled with median, categorical "
         "with mode",
         "0 missing values found (verified, not assumed)", "Script STEP 2.1"),
        ("2. Duplicate handling",
         "df.duplicated() scan, then drop_duplicates()",
         "0 exact duplicate rows found", "Script STEP 2.2"),
        ("3. Noise data",
         "12 domain rules flag impossible values (e.g. speed > 250 km/h, "
         "sine outside [-1, 1]); flagged values replaced by the median",
         "0 impossible values found - dataset is clean", "Script STEP 2.3"),
        ("4. Redundancy",
         "Three checks: correlation scan (|r| > 0.90), Variance Inflation "
         "Factor (> 10), exact-formula test",
         "Dropped Traffic_Flow_Rate (= Density x Speed / 10) and Sin_Time / "
         "Cos_Time (= sin/cos of Hour); kept Hour_of_Day -> 17 features",
         "Script STEP 2.4"),
        ("5. Outlier detection",
         "IQR method: fences at Q1 - 1.5 IQR and Q3 + 1.5 IQR, values capped "
         "(rows preserved)",
         "0 outliers beyond the fences; fences computed per column and stored",
         "Script STEP 2.5"),
        ("6. Categorical encoding",
         "Target: ordinal map Low = 0 < Medium = 1 < High = 2. Inputs: one-hot "
         "(drop_first) for Weather_Condition and Day_of_Week",
         "17 encoded features (3 weather, 7 day categories)", "Script STEP 3.1"),
        ("7. Scaling",
         "StandardScaler (mean 0, std 1) - fitted on the TRAINING set only to "
         "avoid data leakage",
         "Train means approx. 0, stds approx. 1; same scaler applied to test "
         "and live inputs", "Script STEP 3.3"),
        ("8. Classification model development",
         "5 classifiers: Logistic Regression, Decision Tree (depth 6), Random "
         "Forest (300 trees), KNN (k = 15), SVM (RBF). Stratified 80/20 "
         "split, seed 42",
         "3,200 training rows / 800 test rows, class proportions preserved",
         "Script STEPS 3.2 & 4"),
        ("9. Model evaluation",
         "Accuracy plus macro precision / recall / F1 on the held-out test "
         "set (macro = every class counts equally; the High class is only "
         "about 10% of rows)",
         "Random Forest and Decision Tree F1 = 1.000; Logistic Regression "
         "0.911; SVM 0.875; KNN 0.568", "Script STEP 5"),
        ("10. Graphs",
         "7 figures saved to the figures folder: class distribution, "
         "speed-density scatter, correlation heatmap, boxplots, confusion "
         "matrices, model comparison, feature importance",
         "fig1 - fig7 (generated by the pipeline script)", "Script STEP 6"),
        ("11. Results",
         "Best model selected by macro F1 and saved with joblib "
         "(artifacts/best_model.pkl + scaler.pkl); results table exported to "
         "model_results.csv",
         "Best model: Random Forest (Accuracy 1.0000, F1 1.0000) - robust "
         "ensemble that also exposes feature importances", "Script STEP 7"),
    ]
    pipe_df = pd.DataFrame(pipeline_rows, columns=[
        "Required item", "Technique used", "Result on our dataset",
        "Where in the code"])

    tab_steps, tab_models, tab_figs = st.tabs(
        ["Pipeline steps", "Model comparison", "Figures"])

    # --- Tab 1: the 11 required items, grouped like the report ---
    with tab_steps:
        st.markdown('<div class="sub-head">The 11 required items</div>'
                    '<div class="sub-note">Technique, verified result on our '
                    'dataset, and where it lives in '
                    '<span class="mono">traffic_congestion_project.py</span>.'
                    '</div>', unsafe_allow_html=True)
        groups = [("Data cleaning", range(0, 5)),
                  ("Data preprocessing", range(5, 7)),
                  ("Modelling, evaluation and reporting", range(7, 11))]
        for group_name, idx_range in groups:
            rows_html = ""
            for i in idx_range:
                r = pipe_df.iloc[i]
                num, _, title = r["Required item"].partition(". ")
                rows_html += (
                    f'<div class="row"><div class="no">{int(num):02d}</div>'
                    f'<div class="ti">{title}</div>'
                    f'<div class="te-wrap"><div class="te">{r["Technique used"]}</div>'
                    f'<div class="re"><b>Result:</b> {r["Result on our dataset"]}</div></div>'
                    f'<div class="wh">{r["Where in the code"]}</div></div>')
            st.markdown(f'<div class="ptable"><div class="grp">{group_name}</div>'
                        f'{rows_html}</div>', unsafe_allow_html=True)

    # --- Tab 2: live model comparison (table + chart) ---
    with tab_models:
        st.markdown('<div class="sub-head">Model comparison (live, recomputed '
                    'from the same data)</div><div class="sub-note">Identical '
                    'numbers to the report because the split and '
                    'hyper-parameters are seeded (random_state = 42).</div>',
                    unsafe_allow_html=True)

        metric_cfg = {c: st.column_config.ProgressColumn(
                          c, format="%.4f", min_value=0.0, max_value=1.0)
                      for c in ["Accuracy", "Precision (macro)",
                                "Recall (macro)", "F1 (macro)"]}
        st.dataframe(results_df.round(4).set_index("Model"),
                     width="stretch", column_config=metric_cfg)

        st.markdown(html_block(f"""
        <div class="callout"><b>Best model: {sys_bundle['best']}</b> - Accuracy
        <span class="mono">{best_row['Accuracy']:.4f}</span>, F1 (macro)
        <span class="mono">{best_row['F1 (macro)']:.4f}</span> on 800 unseen test
        rows. A near-perfect score is expected here: the dataset follows a clear,
        deterministic congestion pattern (low volume -> Low; high volume + low
        speed -> High), which the tree-based models recover exactly.</div>"""),
                    unsafe_allow_html=True)

        st.markdown(section_html("Test-set metrics by model",
                                 "hover a bar for the exact value"),
                    unsafe_allow_html=True)
        st.altair_chart(model_comparison_chart(results_df), width="stretch")

    # --- Tab 3: figures produced by the pipeline script (STEP 6) ---
    with tab_figs:
        st.markdown('<div class="sub-head">Figures from the pipeline script</div>'
                    '<div class="sub-note">The 7 graphs saved by '
                    '<span class="mono">traffic_congestion_project.py</span> '
                    '(STEP 6), shown as generated.</div>', unsafe_allow_html=True)
        fig_files = find_figures()
        if not fig_files:
            st.info("No figures found. Run traffic_congestion_project.py once "
                    "to generate the figures folder next to app.py.")
        else:
            for start in range(0, len(fig_files), 2):
                cols = st.columns(2, gap="medium")
                for n, (col, f) in enumerate(zip(cols, fig_files[start:start + 2]),
                                             start=start + 1):
                    key = os.path.splitext(os.path.basename(f))[0]
                    title, desc = FIGURE_CAPTIONS.get(
                        key, (key.replace("_", " ").title(), ""))
                    with col, st.container(border=True):
                        st.image(f, width="stretch")
                        st.markdown(f'<div class="figcap"><b>Figure {n}. {title}.'
                                    f'</b> {desc}</div>', unsafe_allow_html=True)
