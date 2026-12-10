# Manila Real-Time Upgrade: Audit and Implementation Plan

Prepared 10 December 2026 in response to the "Manila Real-Time Traffic Congestion Prediction" brief and the professor's request for alternative-route recommendations (for example, when España Boulevard is congested).

Nothing in this document has been tested against the live TomTom API yet. No API key exists for this project yet.

---

## 1. Audit of the current project

**Repository:** `ElyasExe/traffic-congestion-prediction` (one commit, `main`). It is deployed on Streamlit Community Cloud (Python 3.14, default settings).

| Part | What it is now |
|---|---|
| `app.py` | Streamlit app with two pages. **Live Prediction** uses sliders and a dropdown to predict Low / Medium / High with one of 5 classifiers. **Data Mining Pipeline** shows the 11 required items, the model comparison and the 7 figures. The models are retrained at startup. |
| `traffic_congestion_project.py` | The full pipeline: EDA, cleaning, encoding, stratified 80/20 split, scaling, 5 classifiers, evaluation, figures, saved artifacts. |
| `Traffic_Flow_Dataset.csv` | 4,000 rows, 15 columns: vehicle density, speed, flow rate, weather, temperature, visibility, IoT signal / latency / packet loss, hour, day, peak flag, sin/cos time, and the label. |
| Dependencies | streamlit, pandas, numpy, scikit-learn (plus matplotlib, seaborn and joblib for the script). |

### Findings about the dataset (affects what we may claim)

1. **No location and no dates.** The dataset has no coordinates, road names, city or calendar dates, only hour-of-day and day-of-week. Nothing ties it to Manila.
2. **The labels follow an almost fixed rule.** I checked this directly:
   - every row with density ≤ 70 is Low, and none above 70 are;
   - High appears only when density ≥ 131 and speed ≤ 40 km/h.

   This is why the tree models score F1 = 1.000. The dataset looks synthetic or rule-generated, and its source and licence are not documented in the repository.
3. **Consequence:** the current classifier is a valid data mining exercise on this dataset. It **cannot** be presented as validated for Manila or as a real-time forecaster. The brief's section 8 calls this out.

---

## 2. TomTom: what the APIs and the terms allow

Sources I read directly:
- Flow Segment Data documentation (v4, last edited 2026-11-23)
- Calculate Route documentation (v1, last edited 2026-08-07)
- docs.tomtom.com/pricing
- TomTom Distribution Channel and Portal Terms & Conditions (last updated 1 December 2026)

### What the APIs provide

| Need | API | Notes |
|---|---|---|
| Live speed on a road | **Traffic Flow Segment Data** `GET /traffic/services/4/flowSegmentData/absolute/{zoom}/json?point=lat,lon` | Returns `currentSpeed`, `freeFlowSpeed`, `currentTravelTime`, `freeFlowTravelTime`, `confidence` (0–1), `roadClosure`, `frc`, and the segment shape in `coordinates`. **There is no measurement timestamp**, so we must label our own clock as *retrieval time*. |
| Alternative routes | **Routing: Calculate Route** `GET /routing/1/calculateRoute/{A}:{B}/json?traffic=true&maxAlternatives=0..5&computeTravelTimeFor=all&sectionType=traffic` | Each route includes `travelTimeInSeconds`, `trafficDelayInSeconds`, `noTrafficTravelTimeInSeconds`, the route geometry (`legs[].points`), and traffic sections (`JAM`, `ROAD_CLOSURE`, `magnitudeOfDelay`, `delayInSeconds`). **This directly answers the professor's request.** |
| Departure-time estimate | The same Routing API with `departAt=<future time>` | Gives TomTom's *own* travel-time estimate for a future departure. It is a provider estimate, not our model, and must be labeled that way. |

**Free allowance (pricing page):** 20,000 requests per month for Flow Segment Data and 20,000 per month for Routing. No credit card is needed.

### Restrictions in the terms that change the brief

- **Clause 11.4: no storing.** Storing results is prohibited. Caching is allowed only within the cache-control headers, and Flow Segment Data returns `max-age=0`. Caching "for the purpose of scaling results to serve multiple clients or users" is not allowed. The brief's suggestion to cache shared results across users is therefore **not permitted** for TomTom data.
- **Clause 11.6.1: no derived database.** We may not build "any secondary or derived database" from TomTom content. **We cannot collect TomTom observations to train our own 15/30/60-minute forecasting model.**
- **Clause 11.6.8: no traffic enforcement.** TomTom data may not be used for traffic-law enforcement. This does not apply to us, but it is worth stating in the report.
- **Clause 17.3: attribution.** TomTom's copyright and logo attribution is required (through their Copyright API or the notices their services generate).
- **"Evaluation Use" is defined as internal evaluation and testing.** The pages I read do not say whether a free-tier key may run in a publicly deployed app. **This is an open question for TomTom or the professor**, so the public Streamlit link should be treated as a class demonstration.

---

## 3. Recommended scope

| Feature | Plan | Data label shown in the app |
|---|---|---|
| Live monitoring of about 10 candidate points in the City of Manila | TomTom Flow Segment Data, fetched when a page loads or someone presses Refresh. Nothing is stored. | **Observed** (with retrieval time) |
| Map with real segment shapes in green / amber / red / gray, closures styled separately | folium with an OpenStreetMap basemap (with attribution), plus TomTom attribution | Observed / Unavailable / Closed |
| Congestion indicator | `100 × max(0, min(1, 1 − current/free_flow))`. Provisional thresholds: light < 30, moderate 30–60, heavy ≥ 60. Unavailable when either speed is missing or free-flow speed is 0. Readings with low confidence are flagged. | Deterministic monitoring, *not ML* |
| **Alternative route recommendation (professor)** | The user picks an origin and destination in Manila (presets such as UST → Quiapo, or clicks on the map). We call Routing with `traffic=true&maxAlternatives=3`, draw every route, and rank them by live travel time. When a route passes a heavy segment such as España, we show the faster alternative and the minutes saved. | Provider route estimate |
| "Leave later?" comparison | Routing with `departAt` set to now + 15, 30 or 60 minutes | **TomTom estimate**, clearly not our forecast |
| Our own 15/30/60-minute ML forecast | **Disabled and marked "Unavailable: no authorized Manila historical data."** The app will show a persistence baseline (future = current), labeled as a baseline. | Baseline / Unavailable |
| Existing classifier and pipeline page | Kept as the project's data mining component, with an honest note that the data is synthetic or of unknown origin and not Manila-specific | Model trained on the course dataset |

**How to get a real ML forecast later:** obtain a lawful Manila historical dataset (for example from MMDA or another source that permits research use) and run the same pipeline on it with chronological splits and baselines. This is listed as a blocker rather than faked.

### Monitoring locations

The candidate roads from the brief are España Blvd, Quezon Blvd, Rizal Ave, Taft Ave, Roxas Blvd, Claro M. Recto Ave, Quirino Ave, Legarda St, Pedro Gil St and Abad Santos Ave.

- Each point will be checked against the official City of Manila boundary polygon from OpenStreetMap.
- After the key is available, each point will be tested against the API. The returned segment is checked for distance and plausibility before it is enabled.
- The configuration lives in `config/roads.csv` with these columns: segment ID, road, direction, latitude, longitude, enabled, verified.

### Quota estimate (no shared caching allowed)

- Each refresh of 10 points uses 10 Flow requests.
- 20,000 requests a month allows about 2,000 refreshes a month (about 65 a day).
- Each route search uses 1 Routing request.
- Auto-refresh will default to off, with a minimum interval of 10 minutes, a per-session budget and a warning when the budget is reached. HTTP 429 responses are handled with backoff, never rapid retries.

---

## 4. Planned code layout

```
app.py                        pages: Live Map, Route Finder, Forecast (baseline/unavailable), Data Mining Pipeline (kept)
config/roads.csv              validated monitoring points
config/manila_boundary.geojson
services/traffic_api.py       Flow + Routing clients: timeouts, bounded retries, 429 handling, key never logged
services/congestion.py        indicator, thresholds, status (observed/unavailable/closed/stale/low-confidence)
services/geo.py               point-in-Manila check, segment-match check
ml/                           existing pipeline untouched; forecasting stub that reports "unavailable"
tests/                        pytest with mocked API responses (T02–T18); live tests run separately and recorded
.streamlit/secrets.toml.example
```

New dependencies: `requests`, `folium`, `streamlit-folium`, `shapely` (for the point-in-polygon check), `pytest` (development only).

---

## 5. Blockers and decisions needed

1. **TomTom API key.** The team creates a free account at developer.tomtom.com and puts the key in `.streamlit/secrets.toml` locally and in Streamlit Cloud → App settings → Secrets. Claude cannot create the account or handle the key.
2. **Agree to the forecasting scope:** no TomTom data storage, no ML model trained on TomTom data, and our own forecast shown as Unavailable or Baseline.
3. **Public deployment under the free tier:** confirm with the professor that a class demonstration is acceptable, or keep the live features local-only.
4. **Approval before overwriting the deployed app.** Work will happen on a branch first.
