"""
Manila live-traffic pages: Live Traffic Map, Route Finder, Forecast.

Data labels used everywhere on these pages:
  Observed           - TomTom Traffic Flow reading retrieved in this session
  Stale              - an observed reading older than STALE_AFTER_MIN
  Unavailable        - no usable reading (no key, error, missing speeds)
  Closed             - TomTom reports the road closed
  Baseline           - persistence reference, not a model
  TomTom estimate    - TomTom's own routing estimate, not our model
No simulated or demonstration values are ever shown as live data.
"""

import csv
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from services import congestion as cg
from services import forecast as fc
from services import geo
from services.traffic_api import (TomTomError, calculate_routes, fetch_flow,
                                  get_api_key)

HERE = os.path.dirname(os.path.abspath(__file__))
MANILA_TZ = ZoneInfo("Asia/Manila")
MANILA_CENTER = (14.5995, 120.9842)
SESSION_FLOW_BUDGET = 400      # flow requests per browser session
SESSION_ROUTE_BUDGET = 60      # routing requests per browser session
MIN_AUTO_REFRESH_MIN = 10
SOURCE_FLOW = "TomTom Traffic Flow Segment Data API (v4)"
SOURCE_ROUTE = "TomTom Routing API, Calculate Route (v1)"
ATTRIBUTION = ("Traffic and routing data &copy; TomTom. Basemap &copy; "
               "OpenStreetMap contributors (ODbL). City boundary: OpenStreetMap "
               "relation 103703.")


# ---------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------
def _read_csv(name):
    with open(os.path.join(HERE, "config", name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


@st.cache_data(show_spinner=False)
def load_segments():
    """Monitoring points (config/roads.csv). Static project config, so
    caching it is fine; TomTom results are never cached."""
    rows = []
    for r in _read_csv("roads.csv"):
        lat, lon = float(r["latitude"]), float(r["longitude"])
        if r["enabled"].strip().lower() != "true":
            continue
        if not geo.inside_manila(lat, lon):          # T02: never monitor outside
            continue
        two_way = r["direction"].lower().startswith("both")
        rows.append({"segment_id": r["segment_id"], "road": r["road"],
                     "direction": r["direction"], "lat": lat, "lon": lon,
                     "bearing": None if two_way else float(r["bearing_deg"]),
                     "api_verified": r["api_verified"].strip().lower() == "true"})
    return rows


@st.cache_data(show_spinner=False)
def load_places():
    places = []
    for r in _read_csv("places.csv"):
        lat, lon = float(r["latitude"]), float(r["longitude"])
        if geo.inside_manila(lat, lon):
            places.append({"name": r["name"], "lat": lat, "lon": lon})
    return places


# ---------------------------------------------------------------------
# small formatting helpers
# ---------------------------------------------------------------------
def to_manila(dt_utc):
    return dt_utc.astimezone(MANILA_TZ) if dt_utc else None


def fmt_time(dt_utc, with_date=False):
    if not dt_utc:
        return "-"
    fmt = "%d %b %Y, %I:%M %p" if with_date else "%I:%M %p"
    return to_manila(dt_utc).strftime(fmt).lstrip("0") + " PHT"


def fmt_minutes(seconds):
    if seconds is None:
        return "-"
    m = seconds / 60.0
    return f"{m:.0f} min" if m >= 1 else f"{seconds:.0f} s"


def badge(cls, text=None):
    color = cg.CLASS_COLORS.get(cls, "#94A3B8")
    label = text or cg.CLASS_LABELS.get(cls, cls)
    return (f'<span style="display:inline-flex;align-items:center;gap:6px;'
            f'font-size:.85rem;"><span style="width:10px;height:10px;'
            f'border-radius:2px;background:{color};display:inline-block;">'
            f'</span>{label}</span>')


def legend_html():
    items = [("light", "Light (&lt; 30% speed loss)"),
             ("moderate", "Moderate (30 to &lt; 60%)"),
             ("heavy", "Heavy (&ge; 60%)"),
             ("unavailable", "Unavailable"),
             ("closed", "Road closed (dashed)")]
    return ('<div style="display:flex;flex-wrap:wrap;gap:16px;margin:4px 0 8px 0;">'
            + "".join(badge(c, t) for c, t in items) + "</div>")


def notice_html(title, body, tone="info"):
    colors = {"info": ("#EFF6FF", "#BFDBFE"), "warn": ("#FFFBEB", "#FDE68A"),
              "error": ("#FEF2F2", "#FECACA")}
    bg, border = colors[tone]
    return (f'<div style="background:{bg};border:1px solid {border};'
            f'border-radius:6px;padding:12px 16px;margin:0 0 16px 0;'
            f'font-size:.925rem;line-height:1.55;"><b>{title}</b><br>{body}</div>')


def missing_key_html():
    return notice_html(
        "TomTom API key not configured",
        "Live traffic and routes are switched off, and no traffic values are shown "
        "in their place. To enable them, create a free key at developer.tomtom.com "
        "and add <code>TOMTOM_API_KEY = \"...\"</code> to "
        "<code>.streamlit/secrets.toml</code> (local) or to the app's "
        "<b>Secrets</b> on Streamlit Cloud. See the README.", "warn")


def _state():
    ss = st.session_state
    ss.setdefault("obs", {})            # segment_id -> {"data":..., "error":...}
    ss.setdefault("last_ok_utc", None)
    ss.setdefault("last_attempt_utc", None)
    ss.setdefault("flow_calls", 0)
    ss.setdefault("route_calls", 0)
    ss.setdefault("api_status", "Not yet requested")
    ss.setdefault("routes", None)
    return ss


# ---------------------------------------------------------------------
# live flow retrieval (per session only - nothing shared or stored)
# ---------------------------------------------------------------------
def refresh_flow(segments, key):
    ss = _state()
    now = datetime.now(timezone.utc)
    ss.last_attempt_utc = now
    if ss.flow_calls + len(segments) > SESSION_FLOW_BUDGET:
        ss.api_status = (f"Session request budget reached ({SESSION_FLOW_BUDGET} "
                         "flow requests). Showing previous readings as stale.")
        return
    ok = 0
    for seg in segments:
        ss.flow_calls += 1
        try:
            data = fetch_flow(seg["lat"], seg["lon"], key)
        except TomTomError as e:
            prev = ss.obs.get(seg["segment_id"], {}).get("data")
            ss.obs[seg["segment_id"]] = {"data": prev, "error": str(e)}
            if e.kind in ("rate_limit", "auth", "missing_key"):
                ss.api_status = str(e)
                for rest in segments[segments.index(seg) + 1:]:
                    p = ss.obs.get(rest["segment_id"], {}).get("data")
                    ss.obs[rest["segment_id"]] = {"data": p, "error": str(e)}
                break
            continue
        match = geo.segment_match((seg["lat"], seg["lon"]), data["coordinates"],
                                  seg["bearing"])
        data["match"] = match
        ss.obs[seg["segment_id"]] = {"data": data, "error": None}
        ok += 1
    if ok:
        ss.last_ok_utc = datetime.now(timezone.utc)
        if ok == len(segments):
            ss.api_status = f"OK: {ok} of {len(segments)} points answered"
        else:
            ss.api_status = (f"Partial: {ok} of {len(segments)} points answered; "
                             "see the status column")
    elif "budget" not in ss.api_status and "limit" not in ss.api_status \
            and "rejected" not in ss.api_status:
        ss.api_status = "No point answered; see the status column"


def segment_rows(segments):
    """Combine config + latest reading + evaluation for map and table."""
    ss = _state()
    now = datetime.now(timezone.utc)
    rows = []
    for seg in segments:
        entry = ss.obs.get(seg["segment_id"], {})
        data, error = entry.get("data"), entry.get("error")
        match = (data or {}).get("match") or {}
        usable = data if (data and match.get("ok", False)) else None
        ev = cg.evaluate(usable, now)
        if data and not match.get("ok", False):
            note = "Segment mismatch: " + match.get("reason", "")
        elif error and data:
            note = "Last refresh failed; showing previous reading"
        elif error:
            note = error
        elif not data:
            note = "Not requested yet"
        else:
            note = ""
        if ev["low_confidence"]:
            note = (note + "; " if note else "") + "Low confidence reading"
        if ev["stale"]:
            note = (note + "; " if note else "") + \
                f"Stale ({ev['age_min']:.0f} min old)"
        rows.append({**seg, "data": data, "eval": ev, "note": note,
                     "matched": bool(data and match.get("ok", False))})
    return rows


# ---------------------------------------------------------------------
# PAGE: LIVE TRAFFIC MAP
# ---------------------------------------------------------------------
def _segment_map(rows, height=540):
    m = folium.Map(location=MANILA_CENTER, zoom_start=14, tiles="OpenStreetMap",
                   control_scale=True, scroll_wheel_zoom=False)
    folium.GeoJson(geo.manila_geojson(), name="City of Manila",
                   style_function=lambda _: {"color": "#1E40AF", "weight": 2,
                                             "fill": False, "dashArray": "6 4"},
                   tooltip="City of Manila boundary").add_to(m)
    for r in rows:
        ev, data = r["eval"], r["data"]
        color = cg.CLASS_COLORS[ev["cls"]]
        pct = f"{ev['pct']:.0f}%" if ev["pct"] is not None else "-"
        popup = (f"<b>{r['road']}</b> ({r['direction']})<br>"
                 f"Status: {cg.CLASS_LABELS[ev['cls']]}"
                 f"{' (stale)' if ev['stale'] else ''}<br>"
                 f"Speed: {data['current_speed']:.0f} / {data['free_flow_speed']:.0f} km/h<br>"
                 if data and r["matched"] and data.get("current_speed") is not None
                 and data.get("free_flow_speed") is not None else
                 f"<b>{r['road']}</b> ({r['direction']})<br>Status: "
                 f"{cg.CLASS_LABELS[ev['cls']]}<br>")
        popup += (f"Speed loss: {pct}<br>ID: {r['segment_id']}<br>"
                  f"{r['note'] or ''}")
        if data and r["matched"] and len(data["coordinates"]) >= 2:
            folium.PolyLine(data["coordinates"], color=color, weight=7,
                            opacity=0.9,
                            dash_array="8 6" if ev["cls"] == "closed" else None,
                            tooltip=f"{r['road']}: {cg.CLASS_LABELS[ev['cls']]}",
                            popup=folium.Popup(popup, max_width=280)).add_to(m)
        folium.CircleMarker((r["lat"], r["lon"]), radius=5, color="#0F172A",
                            weight=1, fill=True, fill_color=color, fill_opacity=1,
                            tooltip=f"{r['segment_id']}: {r['road']}",
                            popup=folium.Popup(popup, max_width=280)).add_to(m)
    m.fit_bounds([[14.560, 120.955], [14.640, 121.025]])
    return st_folium(m, height=height, use_container_width=True,
                     returned_objects=[], key="live_map")


def render_live_map(page_header_html, kpi_row_html, section_html):
    ss = _state()
    key = get_api_key()
    segments = load_segments()

    st.markdown(page_header_html(
        "Traffic Congestion Prediction System / Live Traffic Map",
        "Manila Traffic Congestion Monitor",
        f"Live speeds on {len(segments)} sampled points on 10 major roads in the "
        "City of Manila. Source: " + SOURCE_FLOW + ". This is monitoring of "
        "current conditions, not a machine-learning prediction."),
        unsafe_allow_html=True)

    if not key:
        st.markdown(missing_key_html(), unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1, 2])
    manual = c1.button("Refresh now", disabled=not key, width="stretch")
    auto = c2.toggle("Auto-refresh", value=False, disabled=not key,
                     help=f"Re-reads TomTom every {MIN_AUTO_REFRESH_MIN}+ minutes "
                          "while this page is open. Each refresh uses "
                          f"{len(segments)} requests.")
    interval = c3.select_slider("Auto-refresh interval (minutes)",
                                options=[10, 15, 30], value=15,
                                disabled=not (key and auto))

    @st.fragment(run_every=timedelta(minutes=interval) if (key and auto) else None)
    def live_body():
        now = datetime.now(timezone.utc)
        due = (ss.last_attempt_utc is None
               or now - ss.last_attempt_utc >= timedelta(minutes=interval))
        if key and (manual or (auto and due) or ss.last_attempt_utc is None):
            with st.spinner("Reading live traffic from TomTom..."):
                refresh_flow(segments, key)
        rows = segment_rows(segments)

        valid = [r for r in rows if r["eval"]["status"] == "observed"]
        heavy = [r for r in valid if r["eval"]["cls"] == "heavy"]
        speeds = [r["data"]["current_speed"] for r in valid]
        missing = sum(1 for r in rows if r["eval"]["status"] == "unavailable"
                      or r["eval"]["stale"])
        st.markdown(kpi_row_html([
            ("Valid monitored points", f"{len(valid)} / {len(rows)}",
             "observed and matched", True),
            ("Heavy congestion", f"{len(heavy)}", "speed loss of 60% or more", True),
            ("Mean observed speed",
             f"{sum(speeds) / len(speeds):.0f} km/h" if speeds else "-",
             "unweighted mean of valid points", True),
            ("Missing or stale", f"{missing}", "unavailable, closed excluded", True),
        ]), unsafe_allow_html=True)

        st.markdown(
            f'<div class="status">Data status: <b>{ss.api_status}</b> &middot; '
            f'Last successful retrieval: <b>{fmt_time(ss.last_ok_utc, True)}</b> '
            f'&middot; Requests this session: {ss.flow_calls}/{SESSION_FLOW_BUDGET}. '
            'Times are when this app retrieved the data (TomTom does not report '
            'a measurement time).</div>', unsafe_allow_html=True)

        st.markdown(section_html("Map", "click a road for details"),
                    unsafe_allow_html=True)
        st.markdown(legend_html(), unsafe_allow_html=True)
        _segment_map(rows)
        st.caption("Each colored line is the road segment TomTom returned for one "
                   "sampled point. These are samples, not citywide coverage, and "
                   "one point does not describe a whole avenue. " +
                   ATTRIBUTION.replace("&copy;", "©"))

        st.markdown(section_html("Live table", "one row per monitored point"),
                    unsafe_allow_html=True)
        table = []
        for r in rows:
            d, ev = r["data"] if r["matched"] else None, r["eval"]
            table.append({
                "ID": r["segment_id"], "Road": r["road"],
                "Direction": r["direction"],
                "Current (km/h)": d["current_speed"] if d else None,
                "Free-flow (km/h)": d["free_flow_speed"] if d else None,
                "Speed loss %": round(ev["pct"], 1) if ev["pct"] is not None else None,
                "Class": cg.CLASS_LABELS[ev["cls"]],
                "Confidence": d["confidence"] if d else None,
                "Retrieved": fmt_time(d["retrieved_utc"]) if d else "-",
                "Notes": r["note"],
            })
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        st.caption(
            "Speed loss % = 100 x max(0, min(1, 1 - current / free-flow)). "
            "Thresholds (light < 30, moderate 30 to < 60, heavy >= 60) are "
            "provisional project choices, not TomTom standards. Readings with "
            f"confidence below {cg.LOW_CONFIDENCE} are flagged (provisional, "
            "not validated). A returned segment more than "
            f"{geo.MAX_MATCH_DISTANCE_M:.0f} m away or running in the wrong "
            "direction is flagged as a mismatch and not used.")

    live_body()


# ---------------------------------------------------------------------
# PAGE: ROUTE FINDER (professor's request: suggest another route)
# ---------------------------------------------------------------------
ROUTE_COLORS = ["#1E40AF", "#7C3AED", "#0E7490", "#BE185D", "#4D7C0F", "#B45309"]


def _heavy_segments_seen():
    """Heavy, matched, non-stale segments from this session's live readings."""
    rows = segment_rows(load_segments())
    return [r for r in rows if r["eval"]["cls"] == "heavy"
            and r["matched"] and not r["eval"]["stale"]]


def _route_map(origin, dest, routes, best_idx, heavy):
    m = folium.Map(location=MANILA_CENTER, zoom_start=14, tiles="OpenStreetMap",
                   control_scale=True, scroll_wheel_zoom=False)
    folium.GeoJson(geo.manila_geojson(), style_function=lambda _: {
        "color": "#64748B", "weight": 1.5, "fill": False,
        "dashArray": "6 4"}).add_to(m)
    order = [i for i in range(len(routes)) if i != best_idx] + [best_idx]
    for i in order:
        r = routes[i]
        best = i == best_idx
        folium.PolyLine(r["points"], color=ROUTE_COLORS[i % len(ROUTE_COLORS)],
                        weight=8 if best else 5, opacity=0.95 if best else 0.55,
                        tooltip=f"{r['label']}: {fmt_minutes(r['travel_s'])}"
                                f"{' (recommended)' if best else ''}").add_to(m)
        for s in r["traffic_sections"]:
            if s["start"] is None or s["end"] is None:
                continue
            pts = r["points"][s["start"]:s["end"] + 1]
            if len(pts) >= 2:
                col = "#B91C1C" if (s["magnitude"] or 0) >= 3 or \
                    s["category"] == "ROAD_CLOSURE" else "#D97706"
                folium.PolyLine(pts, color=col, weight=4, opacity=1,
                                tooltip=f"{r['label']}: {s['category'] or 'Traffic'}, "
                                        f"+{fmt_minutes(s['delay_s'])}").add_to(m)
    for h in heavy:
        folium.PolyLine(h["data"]["coordinates"], color="#B91C1C", weight=10,
                        opacity=0.35, tooltip=f"Heavy now: {h['road']}").add_to(m)
    folium.Marker(origin[:2], tooltip="Start: " + origin[2],
                  icon=folium.Icon(color="green")).add_to(m)
    folium.Marker(dest[:2], tooltip="Destination: " + dest[2],
                  icon=folium.Icon(color="red")).add_to(m)
    pts = [p for r in routes for p in r["points"]]
    m.fit_bounds([[min(p[0] for p in pts), min(p[1] for p in pts)],
                  [max(p[0] for p in pts), max(p[1] for p in pts)]])
    st_folium(m, height=520, use_container_width=True, returned_objects=[],
              key="route_map")


def _pick_point(label, places, default_idx, key_prefix):
    names = [p["name"] for p in places] + ["Custom coordinates"]
    choice = st.selectbox(label, names, index=default_idx, key=key_prefix + "_sel")
    if choice != "Custom coordinates":
        p = places[names.index(choice)]
        return (p["lat"], p["lon"], p["name"]), None
    c1, c2 = st.columns(2)
    lat = c1.number_input("Latitude", value=14.5995, format="%.6f",
                          key=key_prefix + "_lat")
    lon = c2.number_input("Longitude", value=120.9842, format="%.6f",
                          key=key_prefix + "_lon")
    if not geo.inside_manila(lat, lon):            # T02
        return None, "This point is outside the City of Manila."
    return (lat, lon, f"{lat:.5f}, {lon:.5f}"), None


def render_route_finder(page_header_html, kpi_row_html, section_html):
    ss = _state()
    key = get_api_key()
    places = load_places()

    st.markdown(page_header_html(
        "Traffic Congestion Prediction System / Route Finder",
        "Alternative Route Finder",
        "Pick a start and a destination in Manila. TomTom computes the fastest "
        "route with live traffic plus up to 3 alternatives; the app recommends the "
        "fastest and shows which ones run through congestion. Source: "
        + SOURCE_ROUTE + "."), unsafe_allow_html=True)
    if not key:
        st.markdown(missing_key_html(), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        origin, err_o = _pick_point("Start", places, 0, "orig")
    with c2:
        dest, err_d = _pick_point("Destination", places,
                                  min(1, len(places) - 1), "dest")
    for err in (err_o, err_d):
        if err:
            st.error(err)

    heavy = _heavy_segments_seen()
    o1, o2 = st.columns([1, 2])
    n_alt = o1.select_slider("Alternatives", options=[1, 2, 3, 4, 5], value=3)
    avoid = o2.checkbox(
        "Also find a route that avoids heavy roads seen on the Live Traffic Map",
        value=bool(heavy), disabled=not heavy,
        help="Uses this session's live readings. Run the Live Traffic Map first. "
             "Heavy roads now: " + (", ".join(sorted({h['road'] for h in heavy}))
                                    or "none"))

    can_run = bool(key and origin and dest and not err_o and not err_d)
    same = origin and dest and origin[:2] == dest[:2]
    if same:
        st.warning("Start and destination are the same place.")
    if st.button("Find routes", disabled=not can_run or same):
        if ss.route_calls + (2 if avoid and heavy else 1) > SESSION_ROUTE_BUDGET:
            st.error(f"Session routing budget reached ({SESSION_ROUTE_BUDGET}).")
        else:
            try:
                with st.spinner("Asking TomTom for routes with live traffic..."):
                    ss.route_calls += 1
                    routes = calculate_routes(origin[:2], dest[:2], key,
                                              max_alternatives=n_alt)
                    for i, r in enumerate(routes):
                        r["label"] = "Main route" if i == 0 else f"Alternative {i}"
                    if avoid and heavy:
                        ss.route_calls += 1
                        rects = [geo.bbox_rectangle(h["data"]["coordinates"])
                                 for h in heavy][:10]
                        try:
                            extra = calculate_routes(origin[:2], dest[:2], key,
                                                     max_alternatives=0,
                                                     avoid_rectangles=rects)
                            extra[0]["label"] = "Avoids heavy roads"
                            routes.append(extra[0])
                        except TomTomError as e:
                            st.warning("Avoid-route request failed: " + str(e))
                ss.routes = {"routes": routes, "origin": origin, "dest": dest,
                             "retrieved_utc": datetime.now(timezone.utc),
                             "heavy": heavy}
            except TomTomError as e:
                ss.routes = None
                st.error(str(e))

    res = ss.routes
    if not res:
        st.markdown('<div class="empty"><b>No routes yet.</b><br>Choose a start '
                    'and destination and press <b>Find routes</b>.</div>',
                    unsafe_allow_html=True)
        return

    routes = res["routes"]
    for r in routes:
        r["through_heavy"] = sorted({h["road"] for h in res["heavy"]
                                     if geo.route_passes_near(r["points"],
                                                              h["data"]["coordinates"])})
        r["jams"] = sum(1 for s in r["traffic_sections"]
                        if s["category"] in ("JAM", "ROAD_CLOSURE"))
    best_idx = min(range(len(routes)), key=lambda i: routes[i]["travel_s"])
    best, main = routes[best_idx], routes[0]

    saved = main["travel_s"] - best["travel_s"]
    if best_idx != 0 and saved >= 60:
        why = (f" It avoids {', '.join(main['through_heavy'])}, which is heavy right now."
               if main["through_heavy"] and not best["through_heavy"] else "")
        msg = (f"<b>Recommended: {best['label']}</b>, {fmt_minutes(best['travel_s'])}, "
               f"about {fmt_minutes(saved)} faster than the main route.{why}")
    else:
        msg = (f"<b>Recommended: {best['label']}</b>, {fmt_minutes(best['travel_s'])}. "
               "No alternative is meaningfully faster right now.")
        if best["through_heavy"]:
            msg += (" Note: it still passes " + ", ".join(best["through_heavy"])
                    + ", which is heavy; the detours are slower.")
    st.markdown(f'<div class="callout">{msg}<br><span style="font-size:.85rem;'
                f'color:#475569;">TomTom estimate with live traffic, retrieved '
                f'{fmt_time(res["retrieved_utc"], True)}. '
                f'{res["origin"][2]} to {res["dest"][2]}.</span></div>',
                unsafe_allow_html=True)

    _route_map(res["origin"], res["dest"], routes, best_idx, res["heavy"])
    st.caption("Thick line: recommended route. Red and amber overlays: traffic "
               "sections TomTom reports on each route. Faded red: roads that "
               "were heavy on the Live Traffic Map. "
               + ATTRIBUTION.replace("&copy;", "©"))

    st.markdown(section_html("Route comparison", "sorted by travel time"),
                unsafe_allow_html=True)
    table = [{"Route": r["label"] + ("  (recommended)" if i == best_idx else ""),
              "Travel time (min)": round(r["travel_s"] / 60, 1),
              "Traffic delay (min)": round(r["delay_s"] / 60, 1),
              "Without traffic (min)": round(r["no_traffic_s"] / 60, 1)
              if r["no_traffic_s"] is not None else None,
              "Distance (km)": round(r["length_m"] / 1000, 2)
              if r["length_m"] is not None else None,
              "Jams / closures on route": r["jams"],
              "Passes heavy monitored road": ", ".join(r["through_heavy"]) or "-"}
             for i, r in sorted(enumerate(routes), key=lambda t: t[1]["travel_s"])]
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")


# ---------------------------------------------------------------------
# PAGE: FORECAST
# ---------------------------------------------------------------------
def render_forecast(page_header_html, kpi_row_html, section_html):
    ss = _state()
    key = get_api_key()

    st.markdown(page_header_html(
        "Traffic Congestion Prediction System / Forecast",
        "Congestion Forecast (15, 30, 60 minutes)",
        "Future conditions, kept separate from live monitoring. Every number on "
        "this page is labelled with what it is: our model, a baseline, or a "
        "TomTom estimate."), unsafe_allow_html=True)

    st.markdown(notice_html("Our machine-learning forecast: unavailable",
                            fc.ML_FORECAST_STATUS, "warn"), unsafe_allow_html=True)

    # --- 1. persistence baseline per monitored point ---
    st.markdown(section_html("1. Persistence baseline", "assumes no change"),
                unsafe_allow_html=True)
    rows = segment_rows(load_segments())
    usable = [r for r in rows if r["eval"]["status"] == "observed"
              and not r["eval"]["stale"]]
    if not usable:
        st.markdown('<div class="empty"><b>No current readings.</b><br>The '
                    'baseline needs a fresh observation. Open the <b>Live Traffic '
                    'Map</b> page (with an API key configured) first.</div>',
                    unsafe_allow_html=True)
    else:
        labels = [f"{r['road']} ({r['direction']}) [{r['segment_id']}]" for r in usable]
        pick = st.selectbox("Monitored point", labels)
        r = usable[labels.index(pick)]
        issue = r["data"]["retrieved_utc"]
        base = fc.persistence_baseline(r["eval"], issue)
        st.dataframe(pd.DataFrame([{
            "Horizon": f"+{b['horizon_min']} min",
            "Issued (observation retrieved)": fmt_time(b["issued_utc"]),
            "Target time": fmt_time(b["target_utc"]),
            "Baseline class": cg.CLASS_LABELS[b["cls"]],
            "Baseline speed loss %": round(b["pct"], 1),
            "Type": "Baseline (not a model)"} for b in base]),
            hide_index=True, width="stretch")
        st.caption("No uncertainty is shown because none has been validated.")

    st.markdown(section_html("2. Evaluation", "what has and has not been validated"),
                unsafe_allow_html=True)
    st.markdown(
        '<div class="note">No Manila forecasting model has been trained or '
        'evaluated, so there are no forecast metrics to report. The metrics on the '
        '<b>Data Mining Pipeline</b> page belong to the course classifier trained '
        'on <span class="mono">Traffic_Flow_Dataset.csv</span>. That dataset has no '
        'location or dates, and its labels follow a near-deterministic rule, so '
        'those scores do not validate any Manila forecast. A historical trend '
        'chart is also not shown, because TomTom data may not be stored.</div>',
        unsafe_allow_html=True)

    # --- 3. TomTom departure-time estimate ---
    st.markdown(section_html("3. TomTom travel-time estimate by departure time",
                             "provider estimate, not our model"),
                unsafe_allow_html=True)
    if not key:
        st.markdown(missing_key_html(), unsafe_allow_html=True)
        return
    places = load_places()
    names = [p["name"] for p in places]
    c1, c2 = st.columns(2)
    a = c1.selectbox("Start", names, index=0, key="fc_a")
    b = c2.selectbox("Destination", names, index=min(1, len(names) - 1), key="fc_b")
    if a == b:
        st.warning("Start and destination are the same place.")
        return
    if st.button("Get estimates for now, +15, +30 and +60 min"):
        if ss.route_calls + 4 > SESSION_ROUTE_BUDGET:
            st.error(f"Session routing budget reached ({SESSION_ROUTE_BUDGET}).")
            return
        pa, pb = places[names.index(a)], places[names.index(b)]
        issue = datetime.now(timezone.utc).replace(microsecond=0)
        out = []
        for h in (0,) + fc.HORIZONS_MIN:
            target = issue if h == 0 else fc.target_time(issue, h)
            ss.route_calls += 1
            try:
                route = calculate_routes((pa["lat"], pa["lon"]), (pb["lat"], pb["lon"]),
                                         key, max_alternatives=0,
                                         depart_at=None if h == 0 else
                                         target.astimezone(MANILA_TZ))[0]
                out.append({"Departure": "Now" if h == 0 else f"+{h} min",
                            "Target departure time": fmt_time(target),
                            "Estimated travel time (min)": round(route["travel_s"] / 60, 1),
                            "Estimated delay (min)": round(route["delay_s"] / 60, 1),
                            "Type": "TomTom estimate"})
            except TomTomError as e:
                out.append({"Departure": "Now" if h == 0 else f"+{h} min",
                            "Target departure time": fmt_time(target),
                            "Estimated travel time (min)": None,
                            "Estimated delay (min)": None,
                            "Type": "Unavailable: " + str(e)})
                if e.kind in ("rate_limit", "auth"):
                    break
        st.dataframe(pd.DataFrame(out), hide_index=True, width="stretch")
        st.caption(f"Issued {fmt_time(issue, True)}. These are TomTom's own "
                   "estimates for leaving at each time. They are not our model "
                   "and were not evaluated by this project.")
