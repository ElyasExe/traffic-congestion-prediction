"""
TomTom API client: Traffic Flow Segment Data (v4) and Routing Calculate
Route (v1). Server-side only.

Rules this module follows (see docs/UPGRADE_PLAN.md):
* The API key is read from Streamlit secrets or the TOMTOM_API_KEY
  environment variable and is never put in an error message or log line.
* Results are NOT stored or shared between users. TomTom's terms (clause
  11.4) only allow client caching within the response cache headers, and
  Flow Segment Data answers with max-age=0.
* Transient failures (timeouts, 5xx) get a bounded retry with backoff.
  HTTP 429 is never retried immediately.
* Flow Segment Data has no measurement timestamp, so the time recorded here
  is our RETRIEVAL time (UTC), not the time TomTom measured the speed.
"""

import os
import time
from datetime import datetime, timezone

import requests

API_HOST = "https://api.tomtom.com"
FLOW_URL = API_HOST + "/traffic/services/4/flowSegmentData/absolute/{zoom}/json"
ROUTE_URL = API_HOST + "/routing/1/calculateRoute/{locations}/json"
TIMEOUT_S = 15
MAX_RETRIES = 2            # extra attempts after the first, transient errors only
BACKOFF_S = (1.0, 3.0)


class TomTomError(Exception):
    """Sanitised error. `kind` is one of: missing_key, auth, rate_limit,
    timeout, network, server, bad_request, bad_response."""

    MESSAGES = {
        "missing_key": "TomTom API key is not configured.",
        "auth": "TomTom rejected the API key (HTTP 401/403).",
        "rate_limit": "TomTom request limit reached (HTTP 429). Try again later.",
        "timeout": "TomTom did not answer in time.",
        "network": "Could not reach TomTom (network error).",
        "server": "TomTom service error (HTTP 5xx).",
        "bad_request": "TomTom could not process this request (HTTP 400/404).",
        "bad_response": "TomTom returned data in an unexpected format.",
    }

    def __init__(self, kind, status=None, retry_after=None):
        self.kind = kind
        self.status = status
        self.retry_after = retry_after
        super().__init__(self.MESSAGES.get(kind, "TomTom request failed."))


def get_api_key():
    """Return the key from Streamlit secrets or the environment, or None."""
    key = None
    try:
        import streamlit as st
        key = st.secrets.get("TOMTOM_API_KEY")
    except Exception:          # no secrets file / not running in Streamlit
        key = None
    key = key or os.environ.get("TOMTOM_API_KEY")
    key = (key or "").strip()
    return key or None


def _request(method, url, params, key, json_body=None, session=None,
             sleep=time.sleep):
    if not key:
        raise TomTomError("missing_key")
    http = session or requests
    params = dict(params, key=key)
    last_kind = "network"
    for attempt in range(MAX_RETRIES + 1):
        try:
            if method == "POST":
                resp = http.post(url, params=params, json=json_body,
                                 timeout=TIMEOUT_S)
            else:
                resp = http.get(url, params=params, timeout=TIMEOUT_S)
        except requests.Timeout:
            last_kind = "timeout"
        except requests.RequestException:
            last_kind = "network"
        else:
            code = resp.status_code
            if code == 200:
                try:
                    return resp.json(), resp.headers
                except ValueError:
                    raise TomTomError("bad_response", code) from None
            if code in (401, 403):
                raise TomTomError("auth", code)
            if code == 429:
                retry_after = resp.headers.get("Retry-After")
                raise TomTomError("rate_limit", code, retry_after)
            if code in (400, 404, 405, 413):
                raise TomTomError("bad_request", code)
            last_kind = "server" if code >= 500 else "bad_response"
            if code < 500:
                raise TomTomError(last_kind, code)
        if attempt < MAX_RETRIES:
            sleep(BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)])
    raise TomTomError(last_kind)


def _num(v):
    if isinstance(v, bool) or v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_flow(payload, retrieved_utc=None):
    """Validate a Flow Segment Data JSON body into a flat dict."""
    if not isinstance(payload, dict) or not isinstance(
            payload.get("flowSegmentData"), dict):
        raise TomTomError("bad_response")
    seg = payload["flowSegmentData"]
    coords = []
    raw = (seg.get("coordinates") or {}).get("coordinate") or []
    if isinstance(raw, dict):
        raw = [raw]
    for c in raw:
        lat, lon = _num(c.get("latitude")), _num(c.get("longitude"))
        if lat is not None and lon is not None:
            coords.append((lat, lon))
    closure = seg.get("roadClosure")
    return {
        "frc": seg.get("frc"),
        "current_speed": _num(seg.get("currentSpeed")),
        "free_flow_speed": _num(seg.get("freeFlowSpeed")),
        "current_travel_time": _num(seg.get("currentTravelTime")),
        "free_flow_travel_time": _num(seg.get("freeFlowTravelTime")),
        "confidence": _num(seg.get("confidence")),
        "road_closure": closure if isinstance(closure, bool) else None,
        "coordinates": coords,
        "retrieved_utc": retrieved_utc or datetime.now(timezone.utc),
        "time_basis": "retrieval",      # TomTom gives no measurement time
    }


def fetch_flow(lat, lon, key, zoom=10, session=None, sleep=time.sleep):
    """Live flow for the road segment closest to (lat, lon)."""
    payload, _ = _request("GET", FLOW_URL.format(zoom=zoom),
                          {"point": f"{lat},{lon}", "unit": "KMPH"},
                          key, session=session, sleep=sleep)
    return parse_flow(payload)


def parse_routes(payload):
    """Validate a Calculate Route JSON body into a list of route dicts."""
    if not isinstance(payload, dict) or not isinstance(payload.get("routes"), list):
        raise TomTomError("bad_response")
    routes = []
    for r in payload["routes"]:
        summ = r.get("summary") or {}
        points = []
        for leg in r.get("legs") or []:
            for p in leg.get("points") or []:
                lat, lon = _num(p.get("latitude")), _num(p.get("longitude"))
                if lat is not None and lon is not None:
                    points.append((lat, lon))
        sections = []
        for s in r.get("sections") or []:
            if s.get("sectionType") != "TRAFFIC":
                continue
            sections.append({
                "start": s.get("startPointIndex"),
                "end": s.get("endPointIndex"),
                "category": s.get("simpleCategory"),
                "magnitude": s.get("magnitudeOfDelay"),
                "delay_s": _num(s.get("delayInSeconds")),
                "speed_kmh": _num(s.get("effectiveSpeedInKmh")),
            })
        travel = _num(summ.get("travelTimeInSeconds"))
        if travel is None or not points:
            continue
        routes.append({
            "travel_s": travel,
            "delay_s": _num(summ.get("trafficDelayInSeconds")) or 0.0,
            "no_traffic_s": _num(summ.get("noTrafficTravelTimeInSeconds")),
            "length_m": _num(summ.get("lengthInMeters")),
            "departure": summ.get("departureTime"),
            "arrival": summ.get("arrivalTime"),
            "points": points,
            "traffic_sections": sections,
        })
    if not routes:
        raise TomTomError("bad_response")
    return routes


def calculate_routes(origin, destination, key, max_alternatives=3,
                     depart_at=None, avoid_rectangles=None, session=None,
                     sleep=time.sleep):
    """Traffic-aware routes from origin to destination ((lat, lon) tuples).

    depart_at: aware datetime for a future departure (TomTom's own
    estimate), or None for now. avoid_rectangles: list of TomTom
    rectangle dicts; sent with POST because avoidAreas is POST-only.
    """
    locations = f"{origin[0]},{origin[1]}:{destination[0]},{destination[1]}"
    params = {
        "traffic": "true",
        "maxAlternatives": int(max(0, min(5, max_alternatives))),
        "computeTravelTimeFor": "all",
        "sectionType": "traffic",
        "routeType": "fastest",
        "travelMode": "car",
    }
    if depart_at is not None:
        params["departAt"] = depart_at.isoformat(timespec="seconds")
    url = ROUTE_URL.format(locations=locations)
    if avoid_rectangles:
        body = {"avoidAreas": {"rectangles": avoid_rectangles[:10]}}
        payload, _ = _request("POST", url, params, key, json_body=body,
                              session=session, sleep=sleep)
    else:
        payload, _ = _request("GET", url, params, key, session=session,
                              sleep=sleep)
    return parse_routes(payload)
