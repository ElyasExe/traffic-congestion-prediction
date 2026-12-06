# Traffic Congestion Prediction System

Data Mining final project: predicting traffic congestion (**Low / Medium / High**) from vehicle volume, road capacity, environment, network and time features.

The project has two parts:

| File | What it does |
|---|---|
| `traffic_congestion_project.py` | The full data mining pipeline: EDA, cleaning (missing data, duplicates, noise, redundancy, outliers), preprocessing (encoding, stratified split, scaling), 5 classifiers, evaluation and the 7 figures. |
| `app.py` | Streamlit web app. Repeats the same pipeline with the same seed, then lets you predict congestion live and explains each of the 11 required items. |

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>. It trains the 5 models on first load (a few seconds).

**Pages**

- **Live Prediction:** set traffic, environment, network and time inputs, pick a model in the sidebar, and get the predicted congestion level, the confidence and the probability of each class.
- **Data Mining Pipeline:** the 11 required items with the technique, the result on our dataset and the script step; the model comparison table and chart; and the figures from the pipeline script.

## Run the pipeline script

```bash
python traffic_congestion_project.py
```

This regenerates `figures/`, `artifacts/` (saved best model and scaler), `cleaned_traffic_data.csv` and `model_results.csv`.

## Models and results

Stratified 80/20 split (3,200 train / 800 test rows), `random_state = 42`.

| Model | Test F1 (macro) |
|---|---|
| Random Forest (300 trees) | 1.000 |
| Decision Tree (depth 6) | 1.000 |
| Logistic Regression | 0.911 |
| SVM (RBF) | 0.875 |
| KNN (k = 15) | 0.568 |

Best model: **Random Forest**.

## Project structure

```
app.py                          Streamlit app
traffic_congestion_project.py   Data mining pipeline
Traffic_Flow_Dataset.csv        Dataset (4,000 records, 15 columns)
figures/                        Graphs produced by the pipeline (fig1-fig7)
.streamlit/config.toml          App theme
requirements.txt                Python dependencies
```
