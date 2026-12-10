# Traffic Congestion Prediction System

Fundamentals of Data Mining final project. It has two parts:

1. **Manila live traffic** (new). Live road speeds for sampled points in the **City of Manila**, an alternative-route finder, and a forecast panel. Data comes from the TomTom Traffic and Routing APIs.
2. **Course data mining project.** A Low / Medium / High congestion classifier, built with the full data mining pipeline (cleaning, preprocessing, 5 classifiers, evaluation) on `Traffic_Flow_Dataset.csv`.

Live monitoring describes **current** conditions. Machine learning would predict **future** conditions. The app keeps the two apart, and every value is labelled as one of: observed, stale, unavailable, closed, baseline, or TomTom estimate.

## Pages

| Page | What it shows | Data |
|---|---|---|
| **Live Traffic Map** | Current speed, free-flow speed, speed-loss %, class, confidence and retrieval time for 19 sampled points (both directions) on 10 roads. Includes a map with the real road segments, a legend, a live table, manual refresh and optional auto-refresh. | TomTom Traffic Flow Segment Data v4 |
| **Route Finder** | The fastest route with live traffic plus up to 5 alternatives, a recommendation with the minutes saved, and traffic jams drawn on each route. It can also look for a route that **avoids roads that are heavy right now** (for example España Blvd). This is the professor's request. | TomTom Routing v1 |
| **Forecast** | Our ML forecast is **marked unavailable** (see Limitations). The page shows a labelled persistence baseline and TomTom's own travel-time estimate for leaving now, in +15, +30 or +60 minutes. | Baseline / TomTom estimate |
| **Congestion Classifier** | The course classifier: sliders in, Low / Medium / High out, with confidence. | Course dataset |
| **Data Mining Pipeline** | The 11 required items, the model comparison and the 7 figures. | Course dataset |

## Setup

```bash
pip install -r requirements.txt
```

### TomTom API key (needed for the three Manila pages)

1. Create a free account at <https://developer.tomtom.com/> and copy your API key. No credit card is needed. The free tier allows 20,000 Flow Segment requests and 20,000 Routing requests per month.
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and paste the key in:
   ```toml
   TOMTOM_API_KEY = "your-key"
   ```
   `secrets.toml` is ignored by git. **Never commit it.**
3. On Streamlit Community Cloud, go to **App settings → Secrets** and paste the same line there.

Without a key, the Manila pages show **"TomTom API key not configured"** and display no traffic values. Nothing is simulated.

### Run

```bash
streamlit run app.py
```

### Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests in `tests/` use **mocked** TomTom responses, so they need no key and no network. Live tests with a real key are recorded separately in [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md).

## How the live data is handled

- **Congestion indicator:**
  `speed_loss_% = 100 × max(0, min(1, 1 − current_speed / free_flow_speed))`.
  This is a **speed-loss** indicator. It is not a vehicle count and not road occupancy.
  - The thresholds are **provisional project choices, not TomTom standards**: light < 30, moderate 30 to < 60, heavy ≥ 60. They still need to be justified by the team.
  - If either speed is missing, or free-flow speed is 0, the result is unavailable.
  - A road closure gets its own status.
  - Readings with confidence below 0.7 are flagged. This threshold is also provisional.
- **Time:** TomTom Flow Segment Data has no measurement timestamp, so the app shows the time **it retrieved** the data, in Asia/Manila time (stored internally as UTC). A reading older than 15 minutes is marked **stale**.
- **Segment check:** TomTom returns the road segment closest to each point. If that segment is more than 60 m away, or runs the wrong way (for example the opposite carriageway), it is flagged as a mismatch and **not used**.
- **Monitoring points** (`config/roads.csv`):
  - Each point is the midpoint of an OpenStreetMap way on the named road.
  - Every point is checked against the official City of Manila boundary (`config/manila_boundary.geojson`, OSM relation 103703).
  - `api_verified` stays `False` until a live test with a real key confirms the point.
- **Requests and quota:**
  - One refresh calls TomTom once per point (19 requests). Auto-refresh is off by default and runs at most every 10 minutes.
  - Each browser session is capped at 400 flow and 60 routing requests.
  - HTTP 429 is never retried immediately. Other transient errors get at most 2 retries with backoff.
  - Rough monthly total: 19 points × 4 refreshes an hour × 12 hours × 30 days ≈ 27,400 requests. That is **more than the 20,000 free requests**, so continuous polling all day is not possible on the free tier.

## Limitations and licensing (read before presenting)

- **TomTom data is not stored, so our own ML forecast is disabled.** TomTom's terms say storing results is prohibited, except short client caching within the response cache headers. Flow Segment Data sends `max-age=0`, and caching to serve several users is not allowed (clause 11.4). The terms also forbid creating "any secondary or derived database" from TomTom content (clause 11.6.1).
  - The app therefore keeps no history, shares no cached results between users, and does **not** train a forecasting model on TomTom data.
  - A real 15/30/60-minute model needs a separately authorised, timestamped Manila traffic dataset.
- **Course dataset:** `Traffic_Flow_Dataset.csv` has no location or dates. Its labels follow an almost fixed rule: density ≤ 70 is always Low, and High appears only with density ≥ 131 and speed ≤ 40 km/h. That is why the tree models reach F1 = 1.000. Its scores **do not validate** anything about Manila.
- **Free tier and public use:** TomTom defines "Evaluation Use" as internal evaluation and testing. Confirm with your instructor or TomTom before leaving the live pages running on a public link.
- **Attribution:**
  - Traffic and routing data © TomTom. TomTom's terms (clause 17.3) require its copyright and logo attribution; the app shows a text credit.
  - Basemap and boundary © OpenStreetMap contributors (ODbL).
- **Coverage:** the 19 points are samples. One point does not describe a whole avenue, and the map is not citywide coverage.

## Project structure

```
app.py                         Streamlit app (navigation, classifier and pipeline pages)
live_pages.py                  Live Traffic Map, Route Finder, Forecast pages
services/traffic_api.py        TomTom Flow + Routing client (retries, 429, sanitised errors)
services/congestion.py         speed-loss indicator, classes, stale and low-confidence flags
services/geo.py                Manila boundary check, segment matching, avoid areas
services/forecast.py           horizons, persistence baseline, ML-unavailable status
config/roads.csv               monitoring points (from OpenStreetMap, inside Manila)
config/places.csv              route-finder start/destination presets
config/manila_boundary.geojson City of Manila boundary (OSM relation 103703, ODbL)
traffic_congestion_project.py  course data mining pipeline
Traffic_Flow_Dataset.csv       course dataset (4,000 rows, 15 columns)
figures/                       pipeline graphs (fig1-fig7)
tests/                         pytest suite with mocked API responses
docs/UPGRADE_PLAN.md           audit, TomTom findings, plan
docs/TEST_RESULTS.md           actual test results (mocked and live)
```

## Course classifier results

Stratified 80/20 split (3,200 training rows, 800 test rows), `random_state = 42`.

| Model | Test F1 (macro) |
|---|---|
| Random Forest (300 trees) | 1.000 |
| Decision Tree (depth 6) | 1.000 |
| Logistic Regression | 0.911 |
| SVM (RBF) | 0.875 |
| KNN (k = 15) | 0.568 |
