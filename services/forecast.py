"""
Forecast panel logic.

Our own machine-learning forecast is DISABLED: there is no authorised,
timestamped historical traffic dataset for the City of Manila, and
TomTom's terms (clauses 11.4 and 11.6.1) do not allow storing TomTom
observations to build one. What the panel can honestly show instead:

1. A persistence BASELINE: the class at t + h is assumed equal to the class
   observed now. It is a reference point, not a prediction model.
2. TomTom's own travel-time estimate for a departure at t + h (Routing API
   with departAt). That is the provider's estimate, not ours.
"""

from datetime import timedelta

HORIZONS_MIN = (15, 30, 60)

ML_FORECAST_STATUS = (
    "Unavailable: no authorized, timestamped Manila traffic history to train "
    "and evaluate a 15/30/60-minute model. TomTom data may not be stored to "
    "create one (TomTom terms, clauses 11.4 and 11.6.1)."
)


def target_time(issue_utc, horizon_min):
    """Exact target time for a forecast issued at issue_utc."""
    if horizon_min not in HORIZONS_MIN:
        raise ValueError(f"Unsupported horizon: {horizon_min} min")
    return issue_utc + timedelta(minutes=horizon_min)


def persistence_baseline(evaluation, issue_utc):
    """Baseline rows for every horizon from one current evaluation.

    Returns [] when the current reading is not usable (unavailable or
    closed), so nothing is shown in place of missing data.
    """
    if not evaluation or evaluation.get("status") != "observed":
        return []
    return [{"horizon_min": h,
             "issued_utc": issue_utc,
             "target_utc": target_time(issue_utc, h),
             "cls": evaluation["cls"],
             "pct": evaluation["pct"],
             "kind": "baseline"} for h in HORIZONS_MIN]
