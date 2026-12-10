# Test results

## Automated tests: mocked TomTom responses

- Run: 10 December 2026, Windows 11, Python 3.12, Streamlit 1.68, pytest. Command: `pytest -q`.
- Result: **42 passed, 0 failed.**
- No real API key and no network were used. All TomTom responses were test fixtures.

| ID | What is checked | Test(s) | Result |
|---|---|---|---|
| T02 | Points outside the City of Manila are rejected; all 19 configured points are inside | `test_T02_*` | Pass |
| T03 | A returned segment that is too far away or runs the wrong way is flagged and not used | `test_T03_*`, `test_live_map_renders_observed_data` | Pass |
| T04 | A missing key gives a clear "not configured" error | `test_T04_*` | Pass |
| T05 | Invalid key (401/403): sanitised error, key never shown, no retry | `test_T05_*` | Pass |
| T06 | HTTP 429: no immediate retry, Retry-After kept | `test_T06_*` | Pass |
| T07 | Timeout: bounded retries, then unavailable; 503 followed by success recovers | `test_T07_*` | Pass |
| T08 | Missing, zero or invalid speeds give "unavailable", never a number | `test_T08_*`, `test_bad_schema_rejected` | Pass |
| T09 | A road closure gets its own status | `test_T09_*` | Pass |
| T10 | Class boundaries at 30 % and 60 %, values clipped to 0–100 | `test_T10_*` | Pass |
| T13 | Forecast target time is exactly issue time + 15/30/60 min | `test_T13_*` | Pass |
| T14 | No reading means no baseline; ML forecast reported unavailable | `test_T14_*`, `test_forecast_page_shows_labelled_estimates` | Pass |
| T16 | Readings older than 15 min are marked stale; time is labelled as retrieval time | `test_T16_*`, `test_flow_time_is_labelled_retrieval_time` | Pass |
| T17 | Key never appears in errors; no hard-coded key in source; `secrets.toml` is git-ignored | `test_T17_*`, `test_secrets_file_ignored_by_git` | Pass |
| T18 | An empty route response is rejected | `test_T18_*` | Pass |
| Routing | Traffic sections parsed; `traffic=true`; avoid areas sent by POST; `departAt` sent | `test_routes_*`, `test_avoid_areas_*`, `test_route_near_heavy_segment_detected` | Pass |
| UI | Live map, Route Finder and Forecast pages render with mocked data | `test_pages_mocked.py` | Pass |
| **Professor's scenario** | When España is heavy, the Route Finder also requests and lists a route that avoids it | `test_espana_heavy_triggers_avoid_route` | Pass |

## Manual check without a key (local app)

On 10 December 2026, the app was run locally with no `TOMTOM_API_KEY`.

- All three Manila pages show "TomTom API key not configured" and no traffic values.
- The table shows "None" / "Unavailable" for every point.
- The Congestion Classifier and Data Mining Pipeline pages are unchanged.
- The backend functions (`find_csv`, `train_system`, `build_feature_vector`, `interpretation_text`) are identical to the original (AST comparison).

## Live tests with a real TomTom key: NOT RUN YET

These checks need a real key and have not been done. No live result is claimed.

- **T01:** live flow for all 19 points.
- **T03 live:** check that each point returns the intended road and direction, then set `api_verified=True` in `config/roads.csv`.
- **T11:** live routes between the presets.
- **T12:** avoid-route with a real heavy road.
- **T15:** response time.
- **T19:** deployed app with the key set in Secrets.
