"""
UI smoke tests for the Manila pages with MOCKED TomTom functions.
They exercise the code paths that render real readings and routes,
without a key or network. Values here are test fixtures, never shown
in the app.
"""

import os
from datetime import datetime, timezone

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _script(page):
    return f'''
import os, sys
sys.path.insert(0, {ROOT!r})
os.chdir({ROOT!r})
from datetime import datetime, timezone
import live_pages
from services import traffic_api

def fake_flow(lat, lon, key, **kw):
    # heavy on España, light elsewhere; segment shape centred on the point
    heavy = abs(lat - 14.6107) < 0.001 and abs(lon - 120.994) < 0.001
    return {{"frc": "FRC2", "current_speed": 12.0 if heavy else 40.0,
            "free_flow_speed": 45.0, "current_travel_time": 60.0,
            "free_flow_travel_time": 20.0, "confidence": 0.95,
            "road_closure": False,
            "coordinates": [(lat - 0.0004, lon - 0.0004), (lat + 0.0004, lon + 0.0004)],
            "retrieved_utc": datetime.now(timezone.utc), "time_basis": "retrieval"}}

def fake_routes(o, d, key, max_alternatives=3, depart_at=None, avoid_rectangles=None, **kw):
    a = [(o[0] + (d[0]-o[0])*i/10, o[1] + (d[1]-o[1])*i/10) for i in range(11)]
    b = [(p[0] + 0.002, p[1]) for p in a]
    r = lambda pts, t: {{"travel_s": t, "delay_s": 120.0, "no_traffic_s": 400.0,
                        "length_m": 3000.0, "departure": None, "arrival": None,
                        "points": pts, "traffic_sections": [{{"start": 2, "end": 5,
                        "category": "JAM", "magnitude": 3, "delay_s": 120.0, "speed_kmh": 8.0}}]}}
    if avoid_rectangles:
        return [r(b, 700.0)]
    return [r(a, 900.0), r(b, 650.0)][: max_alternatives + 1]

live_pages.fetch_flow = fake_flow
live_pages.calculate_routes = fake_routes
live_pages.get_api_key = lambda: "test-key"

h = lambda c, t, s: f"<h1>{{t}}</h1>"
k = lambda items: "".join(f"{{a}}:{{b}}" for a, b, *_ in items)
sec = lambda t, hint="": t
live_pages.{page}(h, k, sec)
'''


def test_live_map_renders_observed_data():
    at = AppTest.from_string(_script("render_live_map"), default_timeout=60).run()
    assert not at.exception, at.exception
    table = at.dataframe[0].value
    assert len(table) == 19
    assert (table["Class"] == "Heavy").sum() >= 1
    # fake segments always run north-east, so points configured for the
    # opposite direction must be rejected as mismatches (T03), not shown
    unavailable = table[table["Class"] == "Unavailable"]
    assert len(unavailable) >= 1
    assert unavailable["Notes"].str.startswith("Segment mismatch").all()
    assert unavailable["Current (km/h)"].isna().all()


def test_route_finder_recommends_faster_alternative():
    at = AppTest.from_string(_script("render_route_finder"), default_timeout=60).run()
    assert not at.exception, at.exception
    at.button[0].click().run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Recommended: Alternative 1" in text
    # fresh session: no heavy road seen yet, so no avoid-route is requested
    assert len(at.dataframe[0].value) == 2


def test_forecast_page_shows_labelled_estimates():
    at = AppTest.from_string(_script("render_forecast"), default_timeout=60).run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "unavailable" in text.lower()
    at.button[0].click().run()
    assert not at.exception, at.exception
    df = at.dataframe[0].value
    assert list(df["Departure"]) == ["Now", "+15 min", "+30 min", "+60 min"]
    assert set(df["Type"]) == {"TomTom estimate"}


def test_espana_heavy_triggers_avoid_route():
    """Professor's scenario: España is heavy on the live map, so the Route
    Finder also asks TomTom for a route that avoids it."""
    script = _script("render_live_map") + "\nlive_pages.render_route_finder(h, k, sec)\n"
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception, at.exception
    avoid_box = [c for c in at.checkbox if "avoids heavy roads" in c.label][0]
    assert avoid_box.value is True
    find = [b for b in at.button if b.label == "Find routes"][0]
    find.click().run()
    assert not at.exception, at.exception
    routes = at.dataframe[-1].value
    assert any("Avoids heavy roads" in r for r in routes["Route"])
    assert len(routes) == 3
