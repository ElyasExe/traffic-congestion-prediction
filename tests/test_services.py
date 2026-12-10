"""
Automated tests with MOCKED TomTom responses (no network, no real key).
Test IDs refer to the acceptance table in the project brief.
Live integration tests with a real key are separate and recorded in
docs/TEST_RESULTS.md.
"""

import csv
import os
import re
from datetime import datetime, timedelta, timezone

import pytest
import requests

from services import congestion as cg
from services import forecast as fc
from services import geo
from services import traffic_api as api

FAKE_KEY = "TEST-KEY-1234567890-SECRET"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A real monitoring point from config/roads.csv (España Blvd, NE-bound).
ESPANA = (14.610714, 120.994013)


class FakeResp:
    def __init__(self, status=200, body=None, headers=None, bad_json=False):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self._bad = bad_json

    def json(self):
        if self._bad:
            raise ValueError("not json")
        return self._body


class FakeSession:
    """Returns queued responses (or raises queued exceptions)."""

    def __init__(self, *responses):
        self.queue = list(responses)
        self.calls = []

    def _next(self, url, params, **kw):
        self.calls.append({"url": url, "params": params, **kw})
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def get(self, url, params=None, timeout=None):
        return self._next(url, params, timeout=timeout)

    def post(self, url, params=None, json=None, timeout=None):
        return self._next(url, params, json=json, timeout=timeout)


def flow_body(cur=18, free=45, closure=False, conf=0.95, coords=None):
    coords = coords if coords is not None else [
        (14.6101, 120.9933), (14.6107, 120.9940), (14.6113, 120.9947)]
    return {"flowSegmentData": {
        "frc": "FRC2", "currentSpeed": cur, "freeFlowSpeed": free,
        "currentTravelTime": 60, "freeFlowTravelTime": 25,
        "confidence": conf, "roadClosure": closure,
        "coordinates": {"coordinate": [{"latitude": a, "longitude": b}
                                       for a, b in coords]}}}


def no_sleep(_):
    pass


# ---------------------------------------------------------------- T02
def test_T02_outside_city_point_rejected():
    assert geo.inside_manila(*ESPANA)
    assert not geo.inside_manila(14.5547, 121.0244)     # Makati CBD
    assert not geo.inside_manila(14.6760, 121.0437)     # Quezon City
    assert not geo.inside_manila(14.4225, 121.0059)     # mis-geocoded "Rizal Park"


def test_T02_all_configured_points_inside_manila():
    with open(os.path.join(ROOT, "config", "roads.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 10
    for r in rows:
        assert geo.inside_manila(float(r["latitude"]), float(r["longitude"])), r["segment_id"]


# ---------------------------------------------------------------- T03
def test_T03_matching_segment_accepted():
    data = api.parse_flow(flow_body())
    m = geo.segment_match(ESPANA, data["coordinates"], expected_bearing=47)
    assert m["ok"], m


def test_T03_far_segment_flagged():
    far = [(14.6200, 121.0000), (14.6210, 121.0010)]
    m = geo.segment_match(ESPANA, far, expected_bearing=47)
    assert not m["ok"] and "away" in m["reason"]


def test_T03_opposite_direction_flagged():
    data = api.parse_flow(flow_body())
    reversed_coords = list(reversed(data["coordinates"]))
    m = geo.segment_match(ESPANA, reversed_coords, expected_bearing=47)
    assert not m["ok"] and "direction" in m["reason"]


# ---------------------------------------------------------------- T04
def test_T04_missing_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("TOMTOM_API_KEY", raising=False)
    with pytest.raises(api.TomTomError) as e:
        api.fetch_flow(*ESPANA, key=None, session=FakeSession())
    assert e.value.kind == "missing_key"


# ---------------------------------------------------------------- T05
@pytest.mark.parametrize("code", [401, 403])
def test_T05_invalid_key_sanitised(code):
    s = FakeSession(FakeResp(code, {"error": "bad key"}))
    with pytest.raises(api.TomTomError) as e:
        api.fetch_flow(*ESPANA, key=FAKE_KEY, session=s, sleep=no_sleep)
    assert e.value.kind == "auth"
    assert FAKE_KEY not in str(e.value)
    assert len(s.calls) == 1                     # no retry on auth errors


# ---------------------------------------------------------------- T06
def test_T06_rate_limit_not_retried_quickly():
    slept = []
    s = FakeSession(FakeResp(429, headers={"Retry-After": "60"}))
    with pytest.raises(api.TomTomError) as e:
        api.fetch_flow(*ESPANA, key=FAKE_KEY, session=s, sleep=slept.append)
    assert e.value.kind == "rate_limit" and e.value.retry_after == "60"
    assert len(s.calls) == 1 and slept == []


# ---------------------------------------------------------------- T07
def test_T07_timeout_bounded_retries_then_unavailable():
    slept = []
    s = FakeSession(*[requests.Timeout()] * (api.MAX_RETRIES + 1))
    with pytest.raises(api.TomTomError) as e:
        api.fetch_flow(*ESPANA, key=FAKE_KEY, session=s, sleep=slept.append)
    assert e.value.kind == "timeout"
    assert len(s.calls) == api.MAX_RETRIES + 1
    assert len(slept) == api.MAX_RETRIES
    assert cg.evaluate(None)["status"] == "unavailable"     # nothing fabricated


def test_T07_server_error_then_success():
    s = FakeSession(FakeResp(503), FakeResp(200, flow_body()))
    data = api.fetch_flow(*ESPANA, key=FAKE_KEY, session=s, sleep=no_sleep)
    assert data["current_speed"] == 18 and len(s.calls) == 2


# ---------------------------------------------------------------- T08
@pytest.mark.parametrize("cur,free", [(None, 40), (20, None), (20, 0), (20, -5),
                                      ("abc", 40), (-1, 40)])
def test_T08_missing_or_zero_free_flow_unavailable(cur, free):
    assert cg.congestion_pct(cur, free) is None
    obs = {"current_speed": cur, "free_flow_speed": free,
           "retrieved_utc": datetime.now(timezone.utc)}
    assert cg.evaluate(obs)["status"] == "unavailable"


def test_T08_missing_fields_in_response():
    body = {"flowSegmentData": {"frc": "FRC3"}}
    data = api.parse_flow(body)
    assert data["current_speed"] is None
    assert cg.evaluate(data)["status"] == "unavailable"


def test_bad_schema_rejected():
    with pytest.raises(api.TomTomError) as e:
        api.parse_flow({"something": 1})
    assert e.value.kind == "bad_response"


# ---------------------------------------------------------------- T09
def test_T09_road_closure_distinct_status():
    ev = cg.evaluate(api.parse_flow(flow_body(cur=0, free=40, closure=True)))
    assert ev["status"] == "closed" and ev["cls"] == "closed"


# ---------------------------------------------------------------- T10
@pytest.mark.parametrize("cur,free,cls", [
    (100, 100, "light"),     # 0 %
    (71, 100, "light"),      # 29 %
    (70, 100, "moderate"),   # 30 % boundary
    (41, 100, "moderate"),   # 59 %
    (40, 100, "heavy"),      # 60 % boundary
    (0, 100, "heavy"),       # 100 %
    (120, 100, "light"),     # faster than free flow -> clipped to 0 %
])
def test_T10_threshold_boundaries(cur, free, cls):
    pct = cg.congestion_pct(cur, free)
    assert 0 <= pct <= 100
    assert cg.classify_pct(pct) == cls


def test_low_confidence_flag():
    ev = cg.evaluate(api.parse_flow(flow_body(conf=0.5)))
    assert ev["low_confidence"] and ev["status"] == "observed"


# ---------------------------------------------------------------- T13
def test_T13_forecast_target_time_exact():
    issue = datetime(2026, 12, 10, 8, 7, 30, tzinfo=timezone.utc)
    for h in (15, 30, 60):
        assert fc.target_time(issue, h) - issue == timedelta(minutes=h)
    with pytest.raises(ValueError):
        fc.target_time(issue, 45)


# ---------------------------------------------------------------- T14
def test_T14_no_reading_means_no_baseline():
    now = datetime.now(timezone.utc)
    assert fc.persistence_baseline(cg.evaluate(None), now) == []
    closed = cg.evaluate(api.parse_flow(flow_body(closure=True)))
    assert fc.persistence_baseline(closed, now) == []
    ok = cg.evaluate(api.parse_flow(flow_body(cur=10, free=50)))
    rows = fc.persistence_baseline(ok, now)
    assert [r["horizon_min"] for r in rows] == [15, 30, 60]
    assert all(r["kind"] == "baseline" and r["cls"] == "heavy" for r in rows)
    assert "Unavailable" in fc.ML_FORECAST_STATUS


# ---------------------------------------------------------------- T16
def test_T16_stale_reading_flagged():
    old = datetime.now(timezone.utc) - timedelta(minutes=cg.STALE_AFTER_MIN + 5)
    ev = cg.evaluate(api.parse_flow(flow_body(), retrieved_utc=old))
    assert ev["stale"] and ev["age_min"] > cg.STALE_AFTER_MIN


def test_flow_time_is_labelled_retrieval_time():
    data = api.parse_flow(flow_body())
    assert data["time_basis"] == "retrieval"


# ---------------------------------------------------------------- T17
def test_T17_key_never_in_errors_or_source():
    for kind in api.TomTomError.MESSAGES:
        assert FAKE_KEY not in str(api.TomTomError(kind))
    s = FakeSession(requests.ConnectionError(f"https://x?key={FAKE_KEY}"),
                    requests.ConnectionError("x"), requests.ConnectionError("x"))
    with pytest.raises(api.TomTomError) as e:
        api.fetch_flow(*ESPANA, key=FAKE_KEY, session=s, sleep=no_sleep)
    assert FAKE_KEY not in str(e.value) and e.value.kind == "network"
    # no hard-coded TomTom-style key (32 alphanumerics in quotes) in source
    pattern = re.compile(r"""["'][A-Za-z0-9]{32}["']""")
    for folder in ("services", "."):
        for name in os.listdir(os.path.join(ROOT, folder)):
            if name.endswith(".py"):
                text = open(os.path.join(ROOT, folder, name), encoding="utf-8").read()
                assert not pattern.search(text), name


def test_secrets_file_ignored_by_git():
    ignore = open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read()
    assert ".streamlit/secrets.toml" in ignore


# ---------------------------------------------------------------- routing
def route_body():
    pts = [{"latitude": 14.6098 + i * 0.001, "longitude": 120.9894 - i * 0.0005}
           for i in range(12)]
    return {"routes": [
        {"summary": {"lengthInMeters": 2500, "travelTimeInSeconds": 900,
                     "trafficDelayInSeconds": 300,
                     "noTrafficTravelTimeInSeconds": 600},
         "legs": [{"points": pts}],
         "sections": [{"sectionType": "TRAFFIC", "startPointIndex": 2,
                       "endPointIndex": 6, "simpleCategory": "JAM",
                       "magnitudeOfDelay": 3, "delayInSeconds": 240,
                       "effectiveSpeedInKmh": 8},
                      {"sectionType": "CAR", "startPointIndex": 0,
                       "endPointIndex": 11}]},
        {"summary": {"lengthInMeters": 3100, "travelTimeInSeconds": 660,
                     "trafficDelayInSeconds": 30},
         "legs": [{"points": pts[::-1]}], "sections": []}]}


def test_routes_parsed_and_sent_with_traffic():
    s = FakeSession(FakeResp(200, route_body()))
    routes = api.calculate_routes(ESPANA, (14.5989, 120.9838), FAKE_KEY,
                                  max_alternatives=3, session=s, sleep=no_sleep)
    assert len(routes) == 2
    assert routes[0]["traffic_sections"][0]["category"] == "JAM"
    assert len(routes[0]["traffic_sections"]) == 1          # CAR section dropped
    p = s.calls[0]["params"]
    assert p["traffic"] == "true" and p["maxAlternatives"] == 3
    assert min(r["travel_s"] for r in routes) == 660


def test_avoid_areas_use_post_and_depart_at_sent():
    s = FakeSession(FakeResp(200, route_body()))
    rect = geo.bbox_rectangle([(14.610, 120.993), (14.611, 120.994)])
    depart = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
    api.calculate_routes(ESPANA, (14.5989, 120.9838), FAKE_KEY,
                         depart_at=depart, avoid_rectangles=[rect],
                         session=s, sleep=no_sleep)
    call = s.calls[0]
    assert call["json"]["avoidAreas"]["rectangles"][0] == rect
    assert call["params"]["departAt"] == "2026-12-10T18:00:00+00:00"


def test_route_near_heavy_segment_detected():
    seg = [(14.6110, 120.9890), (14.6120, 120.9885)]
    route = [(14.6098 + i * 0.001, 120.9894 - i * 0.0005) for i in range(12)]
    assert geo.route_passes_near(route, seg, step=1)
    assert not geo.route_passes_near(route, [(14.58, 121.00), (14.581, 121.001)], step=1)


# ---------------------------------------------------------------- T18
def test_T18_empty_route_response_rejected():
    with pytest.raises(api.TomTomError):
        api.parse_routes({"routes": []})
