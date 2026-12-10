"""Geometry helpers: City of Manila boundary, distances, segment matching."""

import json
import math
import os
from functools import lru_cache

from shapely.geometry import Point, shape

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOUNDARY_PATH = os.path.join(HERE, "config", "manila_boundary.geojson")

# A returned TomTom segment must pass within this distance of the requested
# point, and (for one-way roads) run within this angle of the expected
# direction, or it is flagged as a mismatch instead of being labelled with
# the configured road name.
MAX_MATCH_DISTANCE_M = 60.0
MAX_BEARING_DIFF_DEG = 60.0


@lru_cache(maxsize=1)
def manila_polygon():
    with open(BOUNDARY_PATH, encoding="utf-8") as f:
        return shape(json.load(f)["geometry"])


@lru_cache(maxsize=1)
def manila_geojson():
    with open(BOUNDARY_PATH, encoding="utf-8") as f:
        return json.load(f)


def inside_manila(lat, lon):
    """True when the WGS84 point lies inside the City of Manila boundary."""
    try:
        return manila_polygon().contains(Point(float(lon), float(lat)))
    except (TypeError, ValueError):
        return False


def haversine_m(a, b):
    """Great-circle distance in metres between (lat, lon) pairs."""
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371000 * math.asin(math.sqrt(h))


def bearing_deg(a, b):
    """Initial bearing from a to b, degrees clockwise from north."""
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    x = math.sin(lon2 - lon1) * math.cos(lat2)
    y = (math.cos(lat1) * math.sin(lat2)
         - math.sin(lat1) * math.cos(lat2) * math.cos(lon2 - lon1))
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def angle_diff(a, b):
    return abs(((a - b + 180) % 360) - 180)


def _point_segment_distance_m(p, a, b):
    """Distance from p to segment a-b (local equirectangular projection)."""
    k = math.cos(math.radians(p[0]))
    ax, ay = (a[1] - p[1]) * k, a[0] - p[0]
    bx, by = (b[1] - p[1]) * k, b[0] - p[0]
    dx, dy = bx - ax, by - ay
    seg2 = dx * dx + dy * dy
    t = 0.0 if seg2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / seg2))
    cx, cy = ax + t * dx, ay + t * dy
    return math.hypot(cx, cy) * 111195.0


def nearest_on_line(point, coords):
    """Return (distance_m, index_of_segment_start) of the closest part of
    the polyline coords [(lat, lon), ...] to point."""
    best = (float("inf"), None)
    for i in range(len(coords) - 1):
        d = _point_segment_distance_m(point, coords[i], coords[i + 1])
        if d < best[0]:
            best = (d, i)
    if len(coords) == 1:
        best = (haversine_m(point, coords[0]), 0)
    return best


def segment_match(point, coords, expected_bearing=None):
    """Check that a returned segment shape belongs to the requested point.

    Returns dict(ok, distance_m, bearing_diff, reason).
    """
    if not coords or len(coords) < 2:
        return {"ok": False, "distance_m": None, "bearing_diff": None,
                "reason": "No segment shape returned"}
    dist, idx = nearest_on_line(point, coords)
    result = {"ok": True, "distance_m": dist, "bearing_diff": None, "reason": ""}
    if dist > MAX_MATCH_DISTANCE_M:
        result.update(ok=False, reason=f"Returned segment is {dist:.0f} m away")
        return result
    if expected_bearing is not None:
        seg_b = bearing_deg(coords[idx], coords[idx + 1])
        diff = angle_diff(seg_b, float(expected_bearing))
        result["bearing_diff"] = diff
        if diff > MAX_BEARING_DIFF_DEG:
            result.update(ok=False,
                          reason=f"Returned segment runs {diff:.0f} deg off the "
                                 "expected direction (opposite carriageway?)")
    return result


def route_passes_near(route_points, segment_coords, max_m=35.0, step=3):
    """True when a route polyline passes within max_m of a segment shape."""
    if not route_points or not segment_coords:
        return False
    for p in route_points[::step]:
        if nearest_on_line(p, segment_coords)[0] <= max_m:
            return True
    return False


def bbox_rectangle(coords, pad_m=40.0):
    """Small avoid-area rectangle around a segment shape (for routing)."""
    lats = [c[0] for c in coords]
    lons = [c[1] for c in coords]
    dlat = pad_m / 111195.0
    dlon = pad_m / (111195.0 * math.cos(math.radians(sum(lats) / len(lats))))
    return {"southWestCorner": {"latitude": min(lats) - dlat,
                                "longitude": min(lons) - dlon},
            "northEastCorner": {"latitude": max(lats) + dlat,
                                "longitude": max(lons) + dlon}}
