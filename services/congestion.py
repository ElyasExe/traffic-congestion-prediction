"""
Current-congestion indicator (deterministic monitoring, NOT machine learning).

    congestion_pct = 100 * max(0, min(1, 1 - current_speed / free_flow_speed))

This is a speed-loss indicator: how far the observed speed is below the
free-flow speed TomTom reports for the same segment. It is not the share of
vehicles on the road and not road occupancy.

The class thresholds below are PROVISIONAL project choices (light < 30,
moderate 30 to < 60, heavy >= 60). They are not TomTom standards and still
have to be justified or validated by the research team.
"""

from datetime import datetime, timezone

LIGHT_MAX = 30.0          # light:    pct < 30
MODERATE_MAX = 60.0       # moderate: 30 <= pct < 60 ; heavy: pct >= 60
LOW_CONFIDENCE = 0.7      # provisional; TomTom documents confidence as 0..1
STALE_AFTER_MIN = 15      # an observation older than this is shown as stale

CLASS_COLORS = {
    "light": "#15803D",
    "moderate": "#D97706",
    "heavy": "#B91C1C",
    "unavailable": "#94A3B8",
    "closed": "#111827",
}
CLASS_LABELS = {
    "light": "Light",
    "moderate": "Moderate",
    "heavy": "Heavy",
    "unavailable": "Unavailable",
    "closed": "Closed",
}


def _number(value):
    """Return value as float when it is a real, finite number; else None."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return v


def congestion_pct(current_speed, free_flow_speed):
    """Speed-loss percentage, or None when it cannot be computed."""
    cur = _number(current_speed)
    free = _number(free_flow_speed)
    if cur is None or free is None or free <= 0 or cur < 0:
        return None
    return 100.0 * max(0.0, min(1.0, 1.0 - cur / free))


def classify_pct(pct):
    """Map a speed-loss percentage to light / moderate / heavy."""
    if pct is None:
        return "unavailable"
    if pct < LIGHT_MAX:
        return "light"
    if pct < MODERATE_MAX:
        return "moderate"
    return "heavy"


def evaluate(observation, now_utc=None):
    """Turn one validated flow observation into a display status.

    observation: dict from services.traffic_api.fetch_flow, or None.
    Returns a dict with keys: status, cls, pct, low_confidence, stale,
    age_min. 'status' is one of observed / closed / unavailable.
    """
    now_utc = now_utc or datetime.now(timezone.utc)
    result = {"status": "unavailable", "cls": "unavailable", "pct": None,
              "low_confidence": False, "stale": False, "age_min": None}
    if not observation:
        return result

    retrieved = observation.get("retrieved_utc")
    if retrieved is not None:
        age = (now_utc - retrieved).total_seconds() / 60.0
        result["age_min"] = age
        result["stale"] = age > STALE_AFTER_MIN

    conf = _number(observation.get("confidence"))
    result["low_confidence"] = conf is not None and conf < LOW_CONFIDENCE

    if observation.get("road_closure") is True:
        result.update(status="closed", cls="closed")
        return result

    pct = congestion_pct(observation.get("current_speed"),
                         observation.get("free_flow_speed"))
    if pct is None:
        return result
    result.update(status="observed", cls=classify_pct(pct), pct=pct)
    return result
