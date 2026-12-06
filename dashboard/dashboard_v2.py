"""
ENG499 Cold-Chain Digital Twin - Dashboard v2 (final, CSE-3)
=============================================================
Extends the Week-2 screen into a first dashboard that talks to the backend API (backend/main.py):
  * Overview            list of shipment units (SUs) with alert flags, alert counts per store
  * Shipment unit       current state at a selectable time (replay): location, last temperature, RSL,
                        alerts, temperature history, journey timeline, RSL checkpoints, event log
  * Depot stock         lots in the depot cold room with remaining shelf life (RSL), replay or live clock
  * Alerts              CSE-1 incidents (MQTT + incident_events.csv) with status: open = ACTIVE, closed, superseded (hidden by default)
  * Distribution plan   IE-2 plan: which lot goes to which store on which route (+ RSL / time-window checks)
  * Live stream         MQTT + replay status (state, cycle, speed, simulated time), live temperature chart, active alerts,
                        depot RSL updating as readings arrive; everything starts clean when CSE-1's replay loop starts a new cycle

Start the backend first (repository root):
    python -m uvicorn backend.main:app --port 8000
Then:
    python -m streamlit run dashboard/dashboard_v2.py
Other API address:  set COLDCHAIN_API=http://host:8000
"""
from __future__ import annotations

import os
from datetime import timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.environ.get("COLDCHAIN_API", "http://127.0.0.1:8000").rstrip("/")
TEMP_LIMIT_C, TEMP_SAFE_C, MIN_RSL_D = 8.0, 4.0, 2.0

st.set_page_config(page_title="Cold-Chain Digital Twin", page_icon="🥛", layout="wide")
st.markdown("<style>[data-testid='stAppDeployButton'], .stAppDeployButton {display: none;}</style>",
            unsafe_allow_html=True)

STATUS_ICON = {"ok": "🟢", "warning": "🟠", "critical": "🔴"}
RISK_ICON = {"SAFE": "🟢 SAFE", "WARNING": "🟠 WARNING", "CRITICAL": "🔴 CRITICAL"}   # CSE-2 risk tier on the P10 lower bound
STATUS_COLOR = {"ok": "#2e7d32", "warning": "#ef6c00", "critical": "#c62828"}
STAGE_COLORS = {"1 · Depot cold room": "#1f77b4", "3 · Vehicle transit": "#2ca02c",
                "4 · Unloading at store": "#ff7f0e", "6 · Display cabinet": "#9467bd"}
COVERAGE_COLORS = {"Monitored": "#2e7d32", "Blind spot": "#c62828"}


# --------------------------------------------------------------------------------------
# API client
# --------------------------------------------------------------------------------------
class ApiError(Exception):
    pass


@st.cache_data(ttl=60, show_spinner=False)
def api_get(path: str, params: tuple = ()):
    try:
        r = requests.get(f"{API}{path}", params=dict(params), timeout=60)
    except requests.RequestException as exc:
        raise ApiError(f"Cannot reach the backend at {API}") from exc
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(f"{r.status_code}: {detail}")
    return r.json()


def get(path: str, **params):
    return api_get(path, tuple(sorted((k, v) for k, v in params.items() if v is not None)))


def fmt_ts(iso: str | None, with_year: bool = False) -> str:
    return "n/a" if not iso else pd.Timestamp(iso).strftime("%d %b %Y %H:%M" if with_year else "%d %b %H:%M")


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _vline(fig: go.Figure, ts: pd.Timestamp, label: str) -> None:
    x = ts.to_pydatetime()
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, xref="x", yref="paper",
                  line=dict(color="#111", width=2, dash="solid"))
    fig.add_annotation(x=x, y=1.0, xref="x", yref="paper", text=label, showarrow=False,
                       yanchor="bottom", font=dict(size=11, color="#111"))


def temperature_figure(temp: dict, journey: dict, as_of: pd.Timestamp) -> go.Figure:
    fig = go.Figure()
    s = pd.DataFrame(temp["series"])
    s["timestamp"] = pd.to_datetime(s["timestamp"])
    for (stage, sid), g in s.groupby(["stage", "sensor_id"], sort=False):
        fig.add_trace(go.Scatter(
            x=g["timestamp"], y=g["temperature_c"], mode="lines", name=f"{sid} · {stage[4:]}",
            line=dict(color=STAGE_COLORS.get(stage, "#444"), width=1.8,
                      dash="dot" if str(sid).endswith("2") else "solid"),
        ))
    hot = s[s["temperature_c"] > TEMP_LIMIT_C]
    if not hot.empty:
        fig.add_trace(go.Scatter(x=hot["timestamp"], y=hot["temperature_c"], mode="markers",
                                 name=f"> {TEMP_LIMIT_C:g} °C", marker=dict(color="#c62828", size=6)))
    for st_ in journey["stages"]:
        if st_["coverage"] == "Blind spot":
            x0, x1 = pd.Timestamp(st_["start"]).to_pydatetime(), pd.Timestamp(st_["end"]).to_pydatetime()
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=0, y1=1, xref="x", yref="paper",
                          fillcolor="rgba(150,150,150,0.25)", line=dict(width=0), layer="below")
            fig.add_annotation(x=x0 + (x1 - x0) / 2, y=1.0, xref="x", yref="paper", yanchor="bottom",
                               text=f"BLIND: {st_['stage'][4:]}<br>{st_['duration']}", showarrow=False,
                               font=dict(size=10, color="#888"))
    end = pd.Timestamp(journey["end"]).to_pydatetime()
    if as_of < pd.Timestamp(journey["end"]):          # "future" part of the replay
        fig.add_shape(type="rect", x0=as_of.to_pydatetime(), x1=end, y0=0, y1=1, xref="x", yref="paper",
                      fillcolor="rgba(255,255,255,0.65)", line=dict(width=0), layer="above")
    _vline(fig, as_of, "now")
    fig.add_hline(y=TEMP_SAFE_C, line_dash="dash", line_color="#2e7d32", annotation_text=f"{TEMP_SAFE_C:g} °C safe",
                  annotation_position="bottom right")
    fig.add_hline(y=TEMP_LIMIT_C, line_dash="dash", line_color="#c62828",
                  annotation_text=f"{TEMP_LIMIT_C:g} °C alert limit", annotation_position="top right")
    fig.update_layout(height=430, hovermode="x unified", margin=dict(l=10, r=10, t=70, b=10),
                      yaxis_title="Temperature (°C)", legend=dict(orientation="h", y=-0.15))
    return fig


def gantt_figure(journey: dict, as_of: pd.Timestamp) -> go.Figure:
    d = pd.DataFrame(journey["stages"])
    d["start"], d["end"] = pd.to_datetime(d["start"]), pd.to_datetime(d["end"])
    fig = px.timeline(d, x_start="start", x_end="end", y="stage", color="coverage",
                      color_discrete_map=COVERAGE_COLORS, text="duration",
                      category_orders={"stage": list(d["stage"])})
    fig.update_yaxes(autorange="reversed", title=None)
    fig.update_traces(textposition="auto", marker_line_width=0)
    _vline(fig, as_of, "now")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="Sensor coverage")
    return fig


def rsl_figure(rsl: dict) -> go.Figure:
    d = pd.DataFrame(rsl["checkpoints"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["checkpoint"], y=d["predicted_days"], mode="lines+markers", name="RSL (days)",
                             line=dict(color="#c62828", width=3)))
    fig.add_trace(go.Scatter(x=d["checkpoint"], y=d["label_days_left"], mode="lines+markers",
                             name="Label days left", line=dict(color="#1f77b4", dash="dash")))
    if d["lower_days"].notna().any():                                  # P10-P90 band (CSE-2 model)
        fig.add_trace(go.Scatter(x=list(d["checkpoint"]) + list(d["checkpoint"])[::-1],
                                 y=list(d["upper_days"]) + list(d["lower_days"])[::-1], fill="toself",
                                 fillcolor="rgba(198,40,40,0.15)", line=dict(width=0), name="P10-P90", hoverinfo="skip"))
    if d["reference_days"].notna().any() and d["lower_days"].notna().any():
        fig.add_trace(go.Scatter(x=d["checkpoint"], y=d["reference_days"], mode="markers", name="reference (sim.)",
                                 marker=dict(symbol="x", size=9, color="#111")))
    cur = rsl.get("current")
    if cur:
        fig.add_trace(go.Scatter(x=[cur["checkpoint"]], y=[cur["predicted_days"]], mode="markers", name="valid now",
                                 marker=dict(size=15, color="rgba(0,0,0,0)", line=dict(color="#111", width=3))))
    fig.add_hline(y=MIN_RSL_D, line_dash="dot", line_color="#c62828", annotation_text="2-day minimum")
    fig.update_layout(height=340, yaxis_title="Days", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=-0.25))
    return fig


# --------------------------------------------------------------------------------------
# Page parts
# --------------------------------------------------------------------------------------
def sidebar():
    with st.sidebar:
        st.title("🥛 Cold-Chain Digital Twin")
        st.caption("ENG499 · CSE-3 · Dashboard v2 (final)")
        try:
            h = get("/health")
            st.success(f"Backend OK · {h['sensor_source']} · {h['sensor_rows']:,} readings", icon="✅")
            mq = h.get("mqtt", {})
            if mq.get("enabled"):
                rp = mq.get("replay") or {}
                st.caption(f"MQTT: {'connected' if mq.get('connected') else 'not connected'} · "
                           f"{mq.get('messages', 0):,} messages"
                           + (f" · replay {rp.get('state')} (cycle {rp.get('cycle')})" if rp.get("received") else ""))
            stores = get("/stores")
        except ApiError as exc:
            st.error(f"{exc}\n\nStart it with:\n`python -m uvicorn backend.main:app --port 8000`")
            st.stop()

        mode = st.radio("SU list", ["All SUs", "✅ Normal (no alerts)", "⚠️ With alerts"])
        status = "normal" if mode.startswith("✅") else ("alert" if mode.startswith("⚠️") else "all")
        store = st.selectbox("Store", ["All stores"] + stores)
        units = get("/shipment-units", status=status, store=None if store == "All stores" else store)
        st.caption(f"{len(units):,} SUs")
        if not units:
            st.warning("No SU found.")
            st.stop()
        labels = {u["su_id"]: f"{STATUS_ICON[u['status']]} {u['su_id']} | {u['store']} | {u['delivery_date']}"
                  for u in units}
        sel = st.selectbox("Shipment unit (SU)", list(labels), format_func=lambda i: labels[i])
        st.caption("🟢 no alert · 🟠 warning · 🔴 critical (low RSL / limit exceeded)")
    return units, sel


def overview_tab(units: list[dict]):
    d = pd.DataFrame(units)
    c = st.columns(4)
    c[0].metric("Shipment units", len(d))
    c[1].metric("🟢 No alert", int((d["status"] == "ok").sum()))
    c[2].metric("🟠 Warning", int((d["status"] == "warning").sum()))
    c[3].metric("🔴 Critical", int((d["status"] == "critical").sum()))

    table = pd.DataFrame({
        "": d["status"].map(STATUS_ICON), "SU": d["su_id"], "Lot": d["lot_id"], "Store": d["store"],
        "Delivered": d["delivery_date"], "Vehicle": d["vehicle_id"], "Crates": d["crates"],
        "RSL at arrival (d)": d["rsl_at_arrival_days"].round(2),
        "Floor wait (h)": d["floor_h"].round(2),
        "🕒": d["floor_alert"].map({True: "🕒", False: ""}),
        "🔥": d["heat_alert"].map({True: "🔥", False: ""}),
        "🔴": d["red_alert"].map({True: "🔴", False: ""}),
    })
    st.dataframe(table, hide_index=True, width="stretch", height=380)
    st.caption("🕒 store-floor wait > 30 min · 🔥 temperature above 8 °C recorded · 🔴 RSL at arrival < 2 d or limit exceeded")

    by_store = d.groupby(["store", "status"]).size().reset_index(name="SUs")
    fig = px.bar(by_store, x="store", y="SUs", color="status", color_discrete_map=STATUS_COLOR,
                 category_orders={"status": ["ok", "warning", "critical"]})
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), xaxis_title=None, legend_title_text="status")
    st.markdown("**Alerts per store**")
    st.plotly_chart(fig, width="stretch")


def _jump(key: str, ts):
    st.session_state[key] = ts


def su_tab(su_id: str):
    try:
        jr = get(f"/shipment-units/{su_id}/journey")
    except ApiError as exc:
        st.error(str(exc))
        return

    start, end = pd.Timestamp(jr["start"]).to_pydatetime(), pd.Timestamp(jr["end"]).to_pydatetime()
    lot = jr.get("lot", {})
    st.subheader(f"{su_id} · {jr['store']} ({jr.get('cabinet_class')})")
    st.caption(f"Outcome: **{jr['outcome']}**"
               + (f" · lot produced {fmt_ts(lot.get('production_time'), True)}, label expiry {lot.get('label_expiry_date')}"
                  if lot else "")
               + f" · vehicle {jr['vehicle_id']} / route {jr['route']} · {jr['crates']} crates")

    # ---- time control (replay) ----------------------------------------------------------
    key = f"asof_{su_id}"
    if key not in st.session_state:
        st.session_state[key] = end
    st.markdown("**Time (replay of the journey)**")
    bcols = st.columns(len(jr["stages"]) + 1)
    for col, s in zip(bcols, jr["stages"]):
        col.button(s["stage"][4:], key=f"{key}_{s['stage']}", width="stretch", on_click=_jump,
                   args=(key, pd.Timestamp(s["start"]).to_pydatetime()))
    bcols[-1].button("End", key=f"{key}_end", width="stretch", on_click=_jump, args=(key, end))
    as_of_dt = st.slider("Time", min_value=start, max_value=end, step=timedelta(minutes=15),
                         format="DD MMM HH:mm", key=key, label_visibility="collapsed")
    as_of_iso = pd.Timestamp(as_of_dt).isoformat()

    try:
        state = get(f"/shipment-units/{su_id}/state", as_of=as_of_iso)
        temp = get(f"/shipment-units/{su_id}/temperature")
        rsl = get(f"/shipment-units/{su_id}/rsl", as_of=as_of_iso)
    except ApiError as exc:
        st.error(str(exc))
        return
    as_of = pd.Timestamp(state["as_of"])

    # ---- current state ---------------------------------------------------------------------
    st.header("Current state")
    banner = {"ok": st.success, "warning": st.warning, "critical": st.error}[state["status"]]
    banner(f"{STATUS_ICON[state['status']]} Status at {fmt_ts(state['as_of'])}: **{state['status'].upper()}**"
           + ("" if state["alerts"] else " · no alerts"))

    loc, lt, rs = state["location"], state["last_temperature"], state["rsl"]
    m = st.columns(4)
    if loc["stage"]:
        m[0].metric("Location", loc["stage"][4:], f"{loc['asset_id']} · {loc['time_in_stage']} here", delta_color="off")
    else:
        m[0].metric("Location", "Not started")
    if lt:
        stale = " · stale" if lt["stale"] else ""
        m[1].metric("Last temperature", f"{lt['value_c']:.1f} °C",
                    f"{lt['sensor_id']} · {lt['age_minutes']:.0f} min ago{stale}",
                    delta_color="inverse" if lt["above_limit"] else "off")
    else:
        m[1].metric("Last temperature", "n/a", "no reading yet", delta_color="off")
    if rs and rs["predicted_days"] is not None:
        extra = f"label: {rs['label_days_left']:.1f} d left · {rs['checkpoint']}" if rs["label_days_left"] is not None else rs["checkpoint"]
        m[2].metric("RSL", f"{rs['predicted_days']:.2f} d", extra, delta_color="off")
    else:
        m[2].metric("RSL", "n/a", "available from arrival at the store", delta_color="off")
    m[3].metric("Peak temperature so far", "n/a" if state["max_temperature_c"] is None else f"{state['max_temperature_c']:.1f} °C",
                f"{state['minutes_above_limit']} min above {TEMP_LIMIT_C:g} °C", delta_color="off")

    for a in state["alerts"]:
        (st.error if a["level"] == "critical" else st.warning)(
            ("🔴 " if a["level"] == "critical" else "⚠️ ") + a["message"])
    if rs and rs.get("source"):
        st.caption(f"RSL source: {rs['source']}" + (f" · risk (P10): {rs['risk_status']}" if rs.get("risk_status") else "") + (f" · P10–P90: {rs['lower_days']:.2f}–{rs['upper_days']:.2f} d (± {rs['uncertainty_days']:.2f})" if rs.get("lower_days") is not None else (f" · uncertainty ± {rs['uncertainty_days']:.2f} d" if rs.get("uncertainty_days") else "")))

    # ---- journey + temperature -------------------------------------------------------------
    st.header("Where it was and when")
    st.plotly_chart(gantt_figure(jr, as_of), width="stretch")
    st.caption(f"Time without sensor coverage (dock + store floor): {jr['blind_spot_hours']:.2f} h")

    st.header("Temperature history")
    if not temp["series"]:
        st.warning("No sensor readings found for the monitored stages of this SU.")
    else:
        st.plotly_chart(temperature_figure(temp, jr, as_of), width="stretch")
        st.caption("Vehicle readings only while the milk was on board. Grey bands = blind spots. "
                   "Isolated sensor spikes are replaced by a rolling median. TS-U07 drift is corrected.")

    st.header("Remaining shelf life (RSL)")
    if rsl["checkpoints"]:
        st.plotly_chart(rsl_figure(rsl), width="stretch")
    else:
        st.info("This SU has no checkpoints in rsl_training_table.csv.")

    with st.expander("Stage table and event log"):
        l, r = st.columns([3, 2])
        stg = pd.DataFrame(jr["stages"])
        stg["start"] = pd.to_datetime(stg["start"]).dt.strftime("%d %b %H:%M")
        stg["end"] = pd.to_datetime(stg["end"]).dt.strftime("%d %b %H:%M")
        l.dataframe(stg[["stage", "location", "start", "end", "duration", "coverage"]], hide_index=True, width="stretch")
        ev = pd.DataFrame(jr["events"])
        ev["timestamp"] = pd.to_datetime(ev["timestamp"]).dt.strftime("%d %b %H:%M")
        r.dataframe(ev, hide_index=True, width="stretch")


# --------------------------------------------------------------------------------------
# Weeks 5-6 pages: depot stock · alerts (CSE-1) · distribution plan (IE-2) · live stream (CSE-1/CSE-2)
# --------------------------------------------------------------------------------------
ALERT_COLORS = {"REFRIGERATION_FAILURE": "#c62828", "CABINET_FAILURE": "#ad1457", "TEMP_ABOVE_8": "#ef6c00",
                "DOOR_OPEN": "#1f77b4", "PRECOOL_MISSING": "#6a1b9a", "OTHER": "#757575"}
SEV_ICON = {"critical": "🔴", "warning": "🟠"}
# alert status (CSE-1): open = rule just met (early warning, still active) · closed = final values · superseded = replaced by a more severe alert
STATUS_BADGE = {"open": "🔔 ACTIVE", "closed": "✔ closed", "superseded": "↪ superseded"}
STATUS_PATTERN = {"open": "/", "closed": "", "superseded": "x"}


def get_live(path: str, **params):
    """Uncached call (live page and live depot RSL must not be served from the 60 s cache)."""
    try:
        r = requests.get(f"{API}{path}", params={k: v for k, v in params.items() if v is not None}, timeout=30)
    except requests.RequestException as exc:
        raise ApiError(f"Cannot reach the backend at {API}") from exc
    if r.status_code != 200:
        raise ApiError(f"{r.status_code}: {r.text[:300]}")
    return r.json()


def _stock_table(lots: list[dict]) -> pd.DataFrame:
    d = pd.DataFrame(lots)
    for c_ in ("rsl_lower_days", "rsl_upper_days"):
        if c_ not in d:
            d[c_] = None
    return pd.DataFrame({
        "": d["status"].map(STATUS_ICON), "Lot": d["lot_id"], "Produced": pd.to_datetime(d["produced_at"]).dt.strftime("%d %b %H:%M"),
        "In depot (h)": d["hours_in_depot"], "Crates in stock": d["crates_in_stock"],
        "Label expiry": d["label_expiry_date"], "Label days left": d["label_days_left"],
        "RSL (d)": d["rsl_days"], "± (d)": d["uncertainty_days"], "Mean °C": d["mean_temp_c"], "Max °C": d["max_temp_c"],
        "P10–P90 (d)": [f"{lo:.1f}–{hi:.1f}" if lo is not None and hi is not None and lo == lo and hi == hi else "" for lo, hi in zip(d["rsl_lower_days"], d["rsl_upper_days"])],
        "Risk (P10)": d["risk_status"].map(RISK_ICON).fillna("") if "risk_status" in d else "",
        "Hours > 8 °C": d["hours_above_8"], "RSL source": d["rsl_source"],
    })


def _stock_figure(lots: list[dict]) -> go.Figure:
    d = pd.DataFrame(lots)
    fig = go.Figure(go.Bar(x=d["lot_id"], y=d["rsl_days"], marker_color=[STATUS_COLOR[s] for s in d["status"]],
                           text=d["rsl_days"].round(1), textposition="outside", name="RSL (days)"))
    fig.add_trace(go.Scatter(x=d["lot_id"], y=d["label_days_left"], mode="markers", name="Label days left",
                             marker=dict(symbol="diamond", size=9, color="#1f77b4")))
    fig.add_hline(y=MIN_RSL_D, line_dash="dot", line_color="#c62828", annotation_text="2-day minimum")
    if d["rsl_lower_days"].notna().any():
        fig.update_traces(selector=dict(type="bar"), error_y=dict(
            type="data", symmetric=False, array=(d["rsl_upper_days"] - d["rsl_days"]).fillna(0),
            arrayminus=(d["rsl_days"] - d["rsl_lower_days"]).fillna(0), color="#555"))
    fig.update_layout(height=320, yaxis_title="Days", margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=-0.25))
    return fig


def _stock_metrics(t: dict):
    c = st.columns(5)
    c[0].metric("Lots in depot", t["lots"])
    c[1].metric("Crates in stock", f"{t['crates']:.0f}")
    c[2].metric("🔴 RSL < 2 d", t["critical"])
    c[3].metric("🟠 Above 8 °C seen", t["warning"])
    c[4].metric("Lowest RSL", "n/a" if t["min_rsl_days"] is None else f"{t['min_rsl_days']:.2f} d")


def stock_tab():
    st.header("🏭 Depot stock · remaining shelf life per lot")
    try:
        clk = get_live("/clock")
    except ApiError as exc:
        st.error(str(exc))
        return
    lo, hi = pd.Timestamp(clk["min"]).to_pydatetime(), pd.Timestamp(clk["max"]).to_pydatetime()
    follow = False
    if clk.get("live_clock"):
        follow = st.toggle(f"Follow the live MQTT clock ({fmt_ts(clk['live_clock'])})", value=False, key="stock_follow")
    if follow:
        as_of_iso = clk["live_clock"]
    else:
        default = min(max(pd.Timestamp(clk["default"]).to_pydatetime(), lo), hi)
        as_of_iso = pd.Timestamp(st.slider("Time (replay)", min_value=lo, max_value=hi, value=default,
                                           step=timedelta(minutes=15), format="DD MMM HH:mm", key="stock_t")).isoformat()
    try:
        stock = get_live("/depot/stock", as_of=as_of_iso)
    except ApiError as exc:
        st.error(str(exc))
        return
    st.caption(f"Stock at **{fmt_ts(stock['as_of'], True)}** · temperature from the database"
               + (" + live MQTT readings" if clk.get("live_clock") else ""))
    _stock_metrics(stock["totals"])
    if not stock["lots"]:
        st.info("No lots in the depot cold room at this time. Move the time slider.")
        return
    st.dataframe(_stock_table(stock["lots"]), hide_index=True, width="stretch", height=min(60 + 35 * len(stock["lots"]), 420))
    st.plotly_chart(_stock_figure(stock["lots"]), width="stretch")
    st.caption("🔴 RSL below the 2-day minimum · 🟠 depot temperature exceeded 8 °C since production. "
               "Risk (P10) = CSE-2 tier on the P10 lower bound: CRITICAL ≤ 1 d, WARNING ≤ 3 d, else SAFE. "
               "Sorted: lowest RSL first (use these lots first).")


def alerts_tab():
    st.header("🚨 Alerts · CSE-1 incidents")
    try:
        sm = get_live("/alerts/summary")
    except ApiError as exc:
        st.error(str(exc))
        return
    labels = sm["labels"]
    c = st.columns(5)
    c[0].metric("Alerts (without superseded)", sm["total"], f"{sm['critical']} critical", delta_color="off")
    c[1].metric("🔔 Active (open)", sm.get("open", 0))
    c[2].metric("✔ Closed", sm.get("closed", 0))
    c[3].metric("↪ Superseded", sm.get("superseded", 0), "hidden by default", delta_color="off")
    c[4].metric("Live updates (open → closed)", sm.get("live_updates", 0))
    t = st.columns(5)
    for col, (k, v) in zip(t, list(sm["by_type"].items())[:5]):
        col.metric(labels.get(k, k), v)
    src = ", ".join(f"{k}: {v}" for k, v in sm["by_source"].items()) or "none yet"
    st.caption(f"Sources → {src}. 'derived' = the twin's own >8 °C rule, used only for types CSE-1 does not deliver "
               f"({', '.join(labels.get(t_, t_) for t_ in sm['derived_types_active']) or '-'}). "
               "Superseded alerts (8.5 °C / 120 min replaced by 9.5 °C / 60 min) are not counted twice.")

    f = st.columns([3, 2, 2, 2])
    types = f[0].multiselect("Type", list(sm["by_type"]), format_func=lambda k: labels.get(k, k), key="al_types")
    status_sel = f[1].multiselect("Status", list(STATUS_BADGE), default=["open", "closed"], format_func=STATUS_BADGE.get, key="al_status")
    source = f[2].selectbox("Source", ["all", "mqtt", "file", "derived"], key="al_src")
    asset = f[3].text_input("Asset (e.g. U07, V1)", key="al_asset")
    g = st.columns([2, 2, 3])
    limit = g[0].slider("Show last", 20, 1000, 300, step=20, key="al_lim")
    show_sup = g[1].checkbox("Show superseded", value=False, key="al_sup", help="Alerts replaced by a more severe one (CSE-1 status 'superseded')")
    only_active = g[2].checkbox("Only active alerts (open)", value=False, key="al_active")
    st_param = ["open"] if only_active else list(status_sel)
    if show_sup and "superseded" not in st_param and not only_active:
        st_param.append("superseded")
    try:
        items = get_live("/alerts", types=",".join(types) or None, asset=asset.strip() or None,
                         source=None if source == "all" else source, limit=limit,
                         status=",".join(st_param) if st_param else None)
    except ApiError as exc:
        st.error(str(exc))
        return
    if not items:
        st.info("No alerts match. (Live alerts appear as soon as CSE-1's detector publishes them; 'open' = active.)")
        return
    d = pd.DataFrame(items)
    d["status"] = d["status"].fillna("closed")
    d["start_dt"], d["end_dt"] = pd.to_datetime(d["start"]), pd.to_datetime(d["end"])
    d["end_plot"] = d["end_dt"].fillna(d["start_dt"] + pd.Timedelta(minutes=30))
    d.loc[d["end_plot"] <= d["start_dt"], "end_plot"] = d["start_dt"] + pd.Timedelta(minutes=30)

    act = d[d["status"] == "open"]
    if not act.empty:
        st.markdown(f"**🔔 {len(act)} active alert(s)** · early warning, final values follow when CSE-1 sends 'closed'")
        for _, a in act.head(6).iterrows():
            (st.error if a["severity"] == "critical" else st.warning)(
                f"🔔 **ACTIVE · {a['label']}** · {a['asset_id']} · since {fmt_ts(a['start'])} · {a['duration_min']} min so far"
                + (f" · peak {a['peak_c']:.1f} °C" if pd.notna(a["peak_c"]) else ""))
    d["status_label"] = d["status"].map(STATUS_BADGE)
    fig = px.timeline(d.head(400), x_start="start_dt", x_end="end_plot", y="asset_id", color="type",
                      pattern_shape="status", pattern_shape_map=STATUS_PATTERN,
                      color_discrete_map=ALERT_COLORS, hover_data=["label", "status_label", "duration_min", "peak_c", "source"])
    fig.update_yaxes(title=None)
    fig.update_layout(height=max(260, 40 * d["asset_id"].nunique() + 120), margin=dict(l=10, r=10, t=20, b=10),
                      legend_title_text="type / status")
    st.plotly_chart(fig, width="stretch")
    st.caption("Hatched = active (open) · plain = closed · crossed = superseded.")
    end_txt = d["end_dt"].dt.strftime("%d %b %H:%M").fillna("")
    end_txt = end_txt.where(d["status"] != "open", end_txt + " (so far)")
    table = pd.DataFrame({
        "Status": d["status_label"], "": d["severity"].map(SEV_ICON), "Type": d["label"], "Asset": d["asset_id"],
        "Sensor": d["sensor_id"], "Start": d["start_dt"].dt.strftime("%d %b %H:%M"), "End": end_txt,
        "Duration (min)": d["duration_min"], "Peak °C": d["peak_c"], "Source": d["source"], "Message": d["message"]})
    st.dataframe(table.style.apply(
        lambda r: ["background-color: #fff3e0; font-weight: 600" if r["Status"] == STATUS_BADGE["open"]
                   else ("color: #888" if r["Status"] == STATUS_BADGE["superseded"] else "") for _ in r], axis=1),
        hide_index=True, width="stretch", height=380)


def plan_tab():
    st.header("🚚 Distribution plan · IE-2")
    try:
        plans = get_live("/plans")
    except ApiError as exc:
        st.error(str(exc))
        return
    if not plans:
        st.info("No plan file yet. IE-2 puts CSV/JSON plans into `student_data/plans/` (schema: `backend/plans.py`).")
        return
    pid = st.selectbox("Plan", [p["plan_id"] for p in plans],
                       format_func=lambda i: next(f"{i} · {p.get('method') or 'n/a'} · {p.get('rows', '?')} stops" for p in plans if p["plan_id"] == i))
    try:
        plan = get_live(f"/plans/{pid}")
    except ApiError as exc:
        st.error(str(exc))
        return
    s = plan["summary"]
    c = st.columns(5)
    c[0].metric("Routes", s["routes"])
    c[1].metric("Stores", s["stores"])
    c[2].metric("Lots", s["lots"])
    c[3].metric("Crates", "n/a" if s["crates"] is None else f"{s['crates']:.0f}")
    c[4].metric("RSL < 2 d at delivery", s["below_min_rsl"])
    mt, bm = plan.get("meta", {}), plan.get("benchmark") or {}
    if mt.get("objective_value") is not None or bm:
        bits = [f"method **{plan.get('method')}**", f"status {mt.get('status')}", f"vehicles used {mt.get('vehicles_used')}",
                f"objective {mt.get('objective_value')}", f"solve time {mt.get('solve_time_sec')} s"]
        if bm.get("exact_objective") is not None or bm.get("heuristic_objective") is not None:
            bits.append(f"exact {bm.get('exact_status')}: {bm.get('exact_objective')} ({bm.get('exact_time_sec')} s) vs "
                        f"heuristic: {bm.get('heuristic_objective')} ({bm.get('heuristic_time_sec')} s)")
        st.caption("IE-2 · " + " · ".join(bits))
    if s["below_min_rsl"]:
        st.error(f"🔴 {s['below_min_rsl']} stop(s) would deliver crates below the {MIN_RSL_D:g}-day minimum RSL.")
    if s["unknown_lots"]:
        st.warning(f"{s['unknown_lots']} stop(s) refer to a lot that is not in lots.csv.")

    st.subheader("Routes")
    r = pd.DataFrame(plan["routes"])
    r["vehicle_id"] = r["vehicle_id"].fillna("-")
    r["last_arrival"] = pd.to_datetime(r["last_arrival"], format="mixed", errors="coerce").dt.strftime("%d %b %H:%M").fillna("-")
    st.dataframe(r.rename(columns={"route_id": "Route", "vehicle_id": "Vehicle", "stops": "Stops", "stores": "Sequence",
                                   "crates": "Crates", "last_arrival": "Last arrival", "below_min_rsl": "RSL<2d"}),
                 hide_index=True, width="stretch")

    st.subheader("Which lot → which store")
    d = pd.DataFrame(plan["rows"])
    d["planned_arrival_dt"] = pd.to_datetime(d["planned_arrival"], format="mixed", errors="coerce")
    st.dataframe(pd.DataFrame({
        "Route": d["route_id"],
        "Stop": d["stop_seq"].map(lambda v: "-" if pd.isna(v) else int(v)),
        "Vehicle": d["vehicle_id"].fillna("-"),
        "Store": d["store_id"],
        "Lot": d["lot_id"],
        "Crates": d["crates"],
        "Arrival": d["planned_arrival_dt"].dt.strftime("%d %b %H:%M").fillna("-"),
        "RSL at delivery (d)": d["rsl_check_days"],
        "RSL basis": d["rsl_source"],
        "⚠️": d["below_min_rsl"].map({True: "🔴 RSL", False: ""}),
    }), hide_index=True, width="stretch", height=min(60 + 35 * len(d), 420))

    if d["planned_arrival_dt"].notna().any():
        fig = px.scatter(d.dropna(subset=["planned_arrival_dt"]), x="planned_arrival_dt", y="route_id", color="store_id",
                         hover_data=["lot_id", "crates", "rsl_check_days"])
        fig.update_traces(marker=dict(size=13, symbol="diamond"))
        fig.update_yaxes(title="vehicle / route")
        fig.update_xaxes(title=None)
        fig.update_layout(height=max(220, 70 * d["route_id"].nunique() + 120), margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Planned arrival of each vehicle at its stores.")

def _live_chart(asset: str, cycle) -> go.Figure | None:
    """Live temperature of one asset from the backend's MQTT buffer (empty right after a replay cycle change)."""
    ser = get_live("/sensors/series", asset=asset, hours=24)
    if not ser["series"]:
        return None
    d = pd.DataFrame(ser["series"])
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    fig = go.Figure()
    for sid, g in d.groupby("sensor_id"):
        fig.add_trace(go.Scatter(x=g["timestamp"], y=g["temperature_c"], mode="lines", name=sid, line=dict(width=2)))
    fig.add_hline(y=TEMP_SAFE_C, line_dash="dash", line_color="#2e7d32", annotation_text=f"{TEMP_SAFE_C:g} °C safe",
                  annotation_position="bottom right")
    fig.add_hline(y=TEMP_LIMIT_C, line_dash="dash", line_color="#c62828", annotation_text=f"{TEMP_LIMIT_C:g} °C alert limit",
                  annotation_position="top right")
    fig.update_layout(height=300, hovermode="x unified", margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Temperature (°C)",
                      legend=dict(orientation="h", y=-0.25), uirevision=f"cycle{cycle}")
    return fig


def _live_body():
    try:
        h = get_live("/health")
        clk = get_live("/clock")
        mq = h.get("mqtt", {})
        rp = clk.get("replay") or h.get("replay") or {}
        c = st.columns(5)
        c[0].metric("MQTT", "connected" if mq.get("connected") else ("not connected" if mq.get("enabled") else "disabled"), mq.get("host"), delta_color="off")
        c[1].metric("Telemetry messages", f"{mq.get('messages', 0):,}")
        c[2].metric("Alert messages", f"{mq.get('alert_messages', 0):,}")
        c[3].metric("Live clock", fmt_ts(clk.get("live_clock")) if clk.get("live_clock") else "n/a")
        c[4].metric("Sensor source", h["sensor_source"].split(" ")[0], h.get("fallback_reason") or None, delta_color="off")
        if not mq.get("enabled"):
            st.info("Live mode is off. Start the backend with `MQTT_ENABLED=1 MQTT_HOST=<broker>`. The values below come from the database.")

        # ---- replay status (CSE-1: coldchain/system/replay) --------------------------------------------
        r = st.columns(5)
        state = rp.get("state")
        r[0].metric("Replay state", "n/a" if not rp.get("received") else str(state),
                    "waiting for coldchain/system/replay" if not rp.get("received") else None, delta_color="off")
        r[1].metric("Replay cycle", "n/a" if rp.get("cycle") is None else rp["cycle"],
                    f"{rp.get('resets', 0)} reset(s)" if rp.get("received") else None, delta_color="off")
        r[2].metric("Speed", "n/a" if not rp.get("speed") else f"×{rp['speed']:g}", f"{rp['speed'] / 1440:g} day/min" if rp.get("speed") else None, delta_color="off")
        r[3].metric("Simulated time", fmt_ts(rp.get("sim_time")) if rp.get("sim_time") else "n/a")
        r[4].metric("Loop", "n/a" if rp.get("loop") is None else ("on" if rp["loop"] else "off"))
        if state == "offline":
            st.warning("CSE-1's replay is offline (last-will message). The values below are the last ones received.")

        # new replay cycle -> everything on this page starts clean (the backend already cleared its buffers)
        prev = st.session_state.get("live_cycle")
        cyc = rp.get("cycle")
        if cyc is not None and prev is not None and cyc != prev:
            st.toast(f"Replay cycle {cyc} started · live charts and alerts cleared", icon="🔄")
        if cyc is not None:
            st.session_state["live_cycle"] = cyc

        latest = get_live("/sensors/latest")
        stock = get_live("/depot/stock")
        live_mode = bool(mq.get("enabled"))
        # live mode: only the alerts of the running stream (history from the files would be hundreds of days older)
        al = get_live("/alerts", limit=8, status="open,closed", source="mqtt" if live_mode else None)
        assets = get_live("/sensors/series")["assets"] if mq.get("enabled") else []
    except ApiError as exc:
        st.error(str(exc))
        return

    if assets:
        st.subheader("Live temperature")
        pick = st.selectbox("Asset", assets, index=assets.index("DEPOT_COLDROOM") if "DEPOT_COLDROOM" in assets else 0, key="live_asset")
        fig = _live_chart(pick, cyc)
        if fig is None:
            st.caption("No readings yet in this cycle.")
        else:
            st.plotly_chart(fig, width="stretch", key=f"live_ts_{cyc}_{pick}")
            st.caption("Cleared automatically when the replay starts a new cycle.")

    l, r_ = st.columns([3, 2])
    with l:
        st.subheader("Latest reading per sensor")
        if latest:
            d = pd.DataFrame(latest)
            d["🔥"] = d["temperature_c"].gt(TEMP_LIMIT_C).map({True: "🔥", False: ""})
            d["timestamp"] = pd.to_datetime(d["timestamp"]).dt.strftime("%d %b %H:%M")
            st.dataframe(d[[c_ for c_ in ("🔥", "asset_id", "sensor_id", "placement", "temperature_c", "timestamp", "quality", "source") if c_ in d]],
                         hide_index=True, width="stretch", height=300)
    with r_:
        st.subheader("Newest alerts")
        for a in al:
            tag = "🔔 **ACTIVE** · " if a.get("status") == "open" else ""
            (st.error if a["severity"] == "critical" else st.warning)(
                f"{tag}{SEV_ICON[a['severity']]} **{a['label']}** · {a['asset_id']} · {fmt_ts(a['start'])}  \n{a['message']}")
        if not al:
            st.success("No live alerts in this cycle yet." if live_mode else "No alerts.")
    st.subheader(f"Depot lots · RSL at {fmt_ts(stock['as_of'])}  ({stock['clock_source']})")
    _stock_metrics(stock["totals"])
    if stock["lots"]:
        st.plotly_chart(_stock_figure(stock["lots"]), width="stretch", key=f"live_rsl_{cyc}_{stock['as_of']}")
        st.caption(f"RSL source: {stock['lots'][0]['rsl_source']}")


def live_tab():
    st.header("📡 Live stream · sensor → RSL → alerts")
    auto = st.toggle("Auto-refresh every 5 s", value=True, key="live_auto")
    st.fragment(run_every=5 if auto else None)(_live_body)()


PAGES = {"📋 Overview": None, "🔎 Shipment unit": None, "🏭 Depot stock": stock_tab, "🚨 Alerts": alerts_tab,
         "🚚 Distribution plan": plan_tab, "📡 Live stream": live_tab}


def main():
    units, sel = sidebar()
    st.title("Digital Twin · Cold-Chain Dashboard")
    page = st.radio("Page", list(PAGES), horizontal=True, label_visibility="collapsed")
    if page == "📋 Overview":
        overview_tab(units)
    elif page == "🔎 Shipment unit":
        su_tab(sel)
    else:
        PAGES[page]()


main()
