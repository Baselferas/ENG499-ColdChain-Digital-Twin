"""
ENG499 Cold-Chain Digital Twin - backend skeleton (CSE-3, Part B)
=================================================================
REST API that returns the current state of a shipment unit (location, last temperature, RSL, alerts).

Run from the repository root:
    pip install -r backend/requirements.txt
    python -m uvicorn backend.main:app --reload --port 8000
Interactive docs:  http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query

from . import alerts as alerts_mod
from . import config as cfg
from . import mqtt_live
from . import plans as plans_mod
from . import rsl as rsl_mod
from . import twin_service as svc
from .data_store import DataStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

STORE: DataStore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global STORE
    STORE = DataStore.load()
    alerts_mod.init(STORE)
    mqtt_live.start()
    yield
    mqtt_live.stop()


app = FastAPI(
    title="ENG499 Cold-Chain Digital Twin API",
    version="0.3.0",
    description="Digital twin backend: shipment-unit state, temperature history, RSL, depot stock, CSE-1 alerts (open/closed/superseded), IE-2 plans, live MQTT + replay status.",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _store() -> DataStore:
    if STORE is None:
        raise HTTPException(503, "Data is still loading")
    return STORE


def _parse_time(value: str | None):
    """ISO time (with or without offset). Offsets are dropped: the project uses local time (UTC+03:00)."""
    if value is None:
        return None
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, f"Invalid time '{value}' (use ISO 8601, e.g. 2025-06-05T10:25:00)") from exc
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


def _check_su(su_id: str) -> None:
    if su_id not in set(_store().index["su_id"]):
        raise HTTPException(404, f"Shipment unit '{su_id}' not found")


# --------------------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------------------
@app.get("/health", tags=["system"])
def health():
    s = _store()
    return {
        "status": "ok",
        "time_zone": "local time of Gaziantep (UTC+03:00); timestamps are returned without offset",
        "sensor_source": s.sensor_source,
        "fallback_reason": s.fallback_reason or None,
        "time_zone_name": cfg.TIMEZONE,
        "data_range": [None if s.t_min is None else s.t_min.isoformat(), None if s.t_max is None else s.t_max.isoformat()],
        "rsl": rsl_mod.status(),
        "alerts": {"files": len(alerts_mod.FILE), "derived": len(alerts_mod.DERIVED), "live": len(alerts_mod.LIVE)},
        "replay": mqtt_live.replay_info(),
        "plans": len(plans_mod.list_plans()),
        "sensor_rows": s.n_readings,
        "assets": len(s.sensors),
        "shipment_units": int(len(s.index)),
        "mqtt": mqtt_live.STATUS,
        "data_rules": s.prep_report,
    }


@app.get("/stores", tags=["shipment units"])
def stores():
    s = _store()
    return sorted(s.index["store"].dropna().unique().tolist())


@app.get("/shipment-units", tags=["shipment units"])
def shipment_units(
    status: str = Query("all", pattern="^(all|normal|alert)$", description="all | normal | alert"),
    store: str | None = Query(None, description="e.g. U07"),
    date_from: str | None = Query(None, description="delivery date >= (YYYY-MM-DD)"),
    date_to: str | None = Query(None, description="delivery date <= (YYYY-MM-DD)"),
    include_warmup: bool = False,
):
    """List of shipment units with alert flags (status: ok / warning / critical)."""
    return svc.list_units(_store(), status, store, _parse_time(date_from), _parse_time(date_to), include_warmup)


@app.get("/shipment-units/{su_id}/state", tags=["shipment units"])
def su_state(su_id: str, as_of: str | None = Query(None, description="ISO time on the SU's journey; default = end")):
    """CURRENT STATE: location, last temperature, RSL and alerts of one shipment unit."""
    _check_su(su_id)
    try:
        return svc.get_state(_store(), su_id, _parse_time(as_of))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/shipment-units/{su_id}/journey", tags=["shipment units"])
def su_journey(su_id: str):
    """Where it was and when: stages (monitored / blind spot) and the event log."""
    _check_su(su_id)
    return svc.get_journey(_store(), su_id)


@app.get("/shipment-units/{su_id}/temperature", tags=["shipment units"])
def su_temperature(su_id: str):
    """Temperature history of all monitored stages (isolated spikes replaced by the rolling median)."""
    _check_su(su_id)
    return svc.get_temperature(_store(), su_id)


@app.get("/shipment-units/{su_id}/rsl", tags=["shipment units"])
def su_rsl(su_id: str, as_of: str | None = None):
    """RSL checkpoints of the SU and the RSL valid at `as_of`."""
    _check_su(su_id)
    return svc.get_rsl(_store(), su_id, _parse_time(as_of))


@app.get("/sensors/latest", tags=["sensors"])
def sensors_latest():
    """Newest reading of every sensor: live MQTT values if MQTT_ENABLED=1, otherwise last row in the database."""
    live = mqtt_live.snapshot()
    return live if live else svc.latest_by_sensor(_store())


@app.get("/sensors/series", tags=["sensors"])
def sensors_series(asset: str | None = Query(None, description="e.g. U07, DEPOT_COLDROOM (omit to list assets with live data)"),
                   hours: float = Query(24, gt=0, le=168)):
    """Live readings (MQTT ring buffer) of one asset. Cleared whenever CSE-1's replay starts a new cycle; `cycle` says which."""
    if asset is None:
        return {"assets": mqtt_live.live_assets(), "cycle": mqtt_live.replay_info()["cycle"]}
    return mqtt_live.series(asset, hours)


@app.get("/live/replay", tags=["system"])
def live_replay():
    """Replay status of CSE-1 (state, cycle, sim_time, speed, loop) + how often the live state was reset."""
    return mqtt_live.replay_info()


# --------------------------------------------------------------------------------------
# Weeks 5-6: clock, depot stock, alerts (CSE-1), distribution plans (IE-2)
# --------------------------------------------------------------------------------------
@app.get("/clock", tags=["system"])
def clock():
    """Replay range, live MQTT clock (simulated time of the stream) and the default replay time."""
    d = svc.data_clock(_store())
    d["replay"] = mqtt_live.replay_info()          # state, cycle, sim_time, speed, loop (CSE-1 coldchain/system/replay)
    return d


@app.get("/depot/stock", tags=["depot"])
def depot_stock(as_of: str | None = Query(None, description="ISO time; default = live MQTT clock or DEMO_CLOCK")):
    """Lots in the depot cold room with remaining shelf life (RSL) at `as_of`."""
    return svc.depot_stock(_store(), _parse_time(as_of))


@app.get("/alerts", tags=["alerts"])
def get_alerts(
    types: str | None = Query(None, description="comma list, e.g. DOOR_OPEN,TEMP_ABOVE_8"),
    asset: str | None = None,
    source: str | None = Query(None, pattern="^(mqtt|file|derived)$"),
    since: str | None = None, until: str | None = None,
    limit: int = Query(500, ge=1, le=5000),
    status: str | None = Query(None, description="comma list of open,closed,superseded (default: open+closed)"),
    include_superseded: bool = Query(False, description="also return alerts replaced by a more severe one"),
):
    """CSE-1 alerts (live MQTT + incident files) and the twin's own >8 C fallback, newest first.
    Every alert has status open (active) / closed / superseded; superseded ones are hidden unless asked for."""
    _store()
    t = [x.strip() for x in types.split(",")] if types else None
    st_ = [x.strip().lower() for x in status.split(",")] if status else None
    return alerts_mod.list_alerts(t, asset, source, _parse_time(since), _parse_time(until), limit, st_, include_superseded)


@app.get("/alerts/summary", tags=["alerts"])
def alerts_summary():
    _store()
    return alerts_mod.summary()


@app.post("/alerts", tags=["alerts"])
def post_alert(payload: dict = Body(...)):
    """Manual / HTTP injection of one alert message (same fields as the MQTT alert) - useful for demos and tests."""
    if not alerts_mod.ingest_live(payload, default_start=mqtt_live.clock() or pd.Timestamp.now()):
        raise HTTPException(422, "Alert has no usable start time / type")
    return {"ok": True}


@app.get("/plans", tags=["distribution plan"])
def plans():
    """Plan files delivered by IE-2 (folder PLANS_DIR)."""
    _store()
    return plans_mod.list_plans()


@app.get("/plans/{plan_id}", tags=["distribution plan"])
def plan(plan_id: str):
    """Which lot goes to which store on which route, plus RSL / time-window checks."""
    try:
        return plans_mod.load_plan(plan_id, _store())
    except KeyError as exc:
        raise HTTPException(404, f"Plan '{plan_id}' not found in {cfg.PLANS_DIR}") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
