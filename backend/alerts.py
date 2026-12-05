"""
Alerts (interface CSE-1 -> CSE-3) - final version.

Three sources are merged into ONE list (each alert says where it came from):
  mqtt     live alert messages published by CSE-1's detector   (mqtt_live.py -> ingest_live)
  file     CSE-1's incident list: *.csv / *.json in <COLDCHAIN_DATA>/alerts/
             incident_events.csv   5,268 merged events (preferred)   columns: event_id, asset_id, sensor_id, primary_type,
                                    all_types, start, end, duration_min, peak_temp_c, rules_fired, severity
             detected_incidents.csv 6,508 rule-level rows - only loaded when incident_events.csv is absent
                                    (or with ALERTS_RULE_LEVEL=1), otherwise every incident would be counted twice
  derived  fallback computed by the twin from the sensor readings: temperature > 8 C for >= ALERT_MIN_MINUTES.
           Only used for a type that CSE-1 does not deliver (mqtt/file) - so nothing is counted twice.

Live MQTT format (topic coldchain/alerts/<asset_id>, QoS 1):
  {alert_id, incident_type, severity, asset_id, sensor_id, placement, start_timestamp, end_timestamp,
   duration_min, peak_temperature_c, message, status}
  incident_type: temp_above_8c, door_left_open, refrigeration_failure, van_loaded_without_precooling, cabinet_failure

STATUS of an alert
  open        rule just met (early warning); end / duration are the values so far     -> shown as ACTIVE
  closed      final start, end, duration and peak                                     -> updates the open alert
  superseded  an open cabinet alert (8.5 C / 120 min) replaced by a more severe one   -> kept, but NOT counted
              (9.5 C / 60 min); it is hidden by default so the incident is not shown twice
  door_left_open arrives once, directly as closed.   Alerts from files / the derived rule are closed.
  Order of strength: superseded > closed > open (a late "open" never re-opens a closed alert).

MATCHING (never by alert_id: CSE-1's detector restarts its counter at every start):
  key = asset_id + incident_type + start_timestamp
A message whose key is already known updates that alert (open -> closed / superseded). The same key is used to
drop a file incident that the live stream already delivers.

Tolerated field names (case-insensitive):
  type      type, primary_type, alert_type, rule, rule_id, code, incident_type, alert
  asset     asset_id, asset, vehicle_id, store, location        sensor  sensor_id (also composite: TS-CR-1+TS-CR-2)
  start     start_timestamp, start, start_time, started_at, timestamp, ts, time     end  end_timestamp, end, ...
  duration  duration_min, duration     value  peak_temperature_c, peak_temp_c, peak_c, ...   message  message, details, ...
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections import OrderedDict

import pandas as pd

from . import config as cfg

log = logging.getLogger("twin.alerts")

TYPES = {
    "REFRIGERATION_FAILURE": ("Refrigeration failure", "critical"),
    "PRECOOL_MISSING": ("Van loaded without pre-cooling", "warning"),
    "DOOR_OPEN": ("Door left open", "warning"),
    "CABINET_FAILURE": ("Cabinet failure", "critical"),
    "TEMP_ABOVE_8": ("Temperature above 8 °C", "critical"),
    "OTHER": ("Other alert", "warning"),
}
STATUSES = ("open", "closed", "superseded")
_RANK = {"open": 0, "closed": 1, "superseded": 2}          # a stronger status is never replaced by a weaker one
_ALIASES = {
    "type": ["incident_type", "primary_type", "type", "alert_type", "rule", "rule_id", "code", "alert"],
    "asset": ["asset_id", "asset", "vehicle_id", "store", "location"],
    "sensor": ["sensor_id", "sensor"],
    "start": ["start_timestamp", "start", "start_time", "started_at", "start_ts", "timestamp", "ts", "time"],
    "end": ["end_timestamp", "end", "end_time", "ended_at", "end_ts"],
    "duration": ["duration_min", "duration"],
    "value": ["peak_temperature_c", "peak_temp_c", "peak_c", "max_temperature_c", "max_temp_c", "temperature_c", "value"],
    "message": ["message", "details", "description", "text"],
    "severity": ["severity", "level"],
    "status": ["status", "state"],
    "all_types": ["all_types"],
    "alert_id": ["alert_id", "event_id"],
}

_LOCK = threading.Lock()
LIVE: "OrderedDict[str, dict]" = OrderedDict()      # id -> alert (from MQTT)
FILE: list[dict] = []
DERIVED: list[dict] = []
STATS = {"live_messages": 0, "live_rejected": 0, "live_updates": 0, "live_resets": 0}


# --------------------------------------------------------------------------------------
# normalisation helpers
# --------------------------------------------------------------------------------------
_CSE1 = {"temp_above_8c": "TEMP_ABOVE_8", "door_left_open": "DOOR_OPEN", "refrigeration_failure": "REFRIGERATION_FAILURE",
         "van_loaded_without_precooling": "PRECOOL_MISSING", "cabinet_failure": "CABINET_FAILURE"}   # CSE-1's incident_type values


def normalize_type(raw) -> str:
    if str(raw).strip().lower() in _CSE1:
        return _CSE1[str(raw).strip().lower()]
    s = re.sub(r"[^a-z0-9]+", " ", str(raw or "").lower()).strip()
    if "refrig" in s or "compressor" in s:
        return "REFRIGERATION_FAILURE"
    if "pre" in s and "cool" in s:
        return "PRECOOL_MISSING"
    if "door" in s:
        return "DOOR_OPEN"
    if "cabinet" in s or "display" in s:
        return "CABINET_FAILURE"
    if "temp" in s or "8" in s or "above" in s or "high" in s or "excursion" in s:
        return "TEMP_ABOVE_8"
    return "OTHER"


def normalize_status(raw, has_end: bool = True) -> str:
    """open | closed | superseded. Without a status field: an alert with an end time is closed (file / HTTP alerts)."""
    s = str(raw or "").strip().lower()
    if s in ("open", "opened", "active", "ongoing"):
        return "open"
    if s in ("superseded", "replaced", "supersede"):
        return "superseded"
    if s in ("closed", "close", "ended", "resolved", "done"):
        return "closed"
    return "closed" if has_end else "open"


def _first(rec: dict, key: str):
    low = {str(k).lower(): v for k, v in rec.items()}
    for k in _ALIASES[key]:
        v = low.get(k)
        if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "":
            continue
        return v
    return None


def _ts(v):
    """Any ISO time -> naive Turkey local time (Europe/Istanbul), as everywhere in the twin."""
    if v is None:
        return None
    try:
        t = pd.Timestamp(v)
    except (ValueError, TypeError):
        return None
    if pd.isna(t):
        return None
    if t.tzinfo is not None:
        t = t.tz_convert(cfg.TIMEZONE).tz_localize(None)
    return t


def _num(v):
    try:
        f = float(v)
        return None if pd.isna(f) else round(f, 2)
    except (TypeError, ValueError):
        return None


def clean_sensor(v) -> str | None:
    """'TS-CR-1+TS-CR-2' stays; CSE-1's merged file also has repeats ('TS-CR-1+TS-CR-1+TS-CR-2+TS-CR-2') -> de-duplicated."""
    if v is None:
        return None
    parts = [x.strip() for x in str(v).split("+") if x.strip()]
    return "+".join(dict.fromkeys(parts)) or None


def alert_key(typ: str, asset, start) -> str:
    """Matching key: asset_id + incident_type + start_timestamp (NOT alert_id: it restarts with every detector start)."""
    return f"{asset}|{typ}|{pd.Timestamp(start).isoformat()}"


def make_alert(rec: dict, source: str, topic: str | None = None, default_start=None) -> dict | None:
    """Raw record (CSV row / JSON / MQTT payload) -> normalised alert dict, or None if it has no usable time."""
    raw_type = _first(rec, "type") or (topic or "")
    typ = normalize_type(raw_type)
    start = _ts(_first(rec, "start")) or default_start
    if start is None:
        return None
    start = pd.Timestamp(start)
    end = _ts(_first(rec, "end"))
    label, sev = TYPES[typ]
    sev_in = str(_first(rec, "severity") or "").lower()
    if sev_in in ("critical", "warning"):
        sev = sev_in
    elif sev_in in ("high", "error", "alarm"):
        sev = "critical"
    asset = _first(rec, "asset")
    asset = None if asset is None else str(asset)
    dur = _num(_first(rec, "duration"))
    if dur is None and end is not None:
        dur = round((end - start).total_seconds() / 60, 1)
    key = alert_key(typ, asset, start)
    status = normalize_status(_first(rec, "status"), has_end=end is not None)
    peak = _num(_first(rec, "value"))
    all_types = _first(rec, "all_types")
    msg = _first(rec, "message")
    if msg is None:
        msg = f"{label} · {asset or 'unknown asset'}"
        if dur is not None:
            msg += f" · {dur:g} min"
        if peak is not None:
            msg += f" (peak {peak:g} °C)"
        if all_types and "+" in str(all_types):
            msg += f" · merged: {str(all_types).replace('+', ' + ')}"
    return {
        "id": hashlib.md5(key.encode()).hexdigest()[:10], "key": key,
        "alert_id": None if _first(rec, "alert_id") is None else str(_first(rec, "alert_id")),     # info only, never used for matching
        "type": typ, "label": label, "severity": sev, "status": status, "asset_id": asset,
        "sensor_id": clean_sensor(_first(rec, "sensor")),                                          # e.g. "TS-CR-1+TS-CR-2"
        "start": start.isoformat(), "end": None if end is None else end.isoformat(),
        "duration_min": dur, "peak_c": peak, "message": str(msg),
        "all_types": None if all_types is None else str(all_types),
        "source": source, "raw_type": None if raw_type == "" else str(raw_type),
    }


# --------------------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------------------
def ingest_live(payload: dict, topic: str | None = None, default_start=None) -> bool:
    """Called for every alert message (MQTT or POST /alerts). Same key => update (open -> closed / superseded)."""
    a = make_alert(payload, "mqtt", topic, default_start)
    with _LOCK:
        if a is None:
            STATS["live_rejected"] += 1
            return False
        STATS["live_messages"] += 1
        old = LIVE.get(a["id"])
        if old is not None:
            STATS["live_updates"] += 1
            if a["status"] == "open" and old["status"] != "open":
                return True                                  # stale / repeated "open" after closed or superseded: ignore
            if old["status"] == "superseded":
                a["status"] = "superseded"                   # a later "closed" only brings the final numbers
            a["first_status"] = old.get("first_status", old["status"])
        else:
            a["first_status"] = a["status"]
        LIVE[a["id"]] = a
        LIVE.move_to_end(a["id"])
        while len(LIVE) > 5000:
            LIVE.popitem(last=False)
    return True


def reset_live() -> None:
    """New replay cycle: forget the live alerts of the previous cycle (file / derived alerts stay)."""
    with _LOCK:
        LIVE.clear()
        STATS["live_resets"] += 1


def _file_list() -> list:
    if not cfg.ALERTS_DIR.exists():
        return []
    files = [p for p in sorted(cfg.ALERTS_DIR.glob("*")) if p.suffix.lower() in (".csv", ".json")]
    merged = [p for p in files if p.stem.lower().startswith("incident_events")]
    if merged and not cfg.ALERTS_RULE_LEVEL:                 # merged events replace the rule-level list (no double counting)
        skipped = [p.name for p in files if p.stem.lower().startswith("detected_incidents")]
        if skipped:
            log.info("Alert files %s skipped: %s already holds the merged events", skipped, merged[0].name)
        files = [p for p in files if not p.stem.lower().startswith("detected_incidents")]
    return files


def load_files() -> list[dict]:
    out: list[dict] = []
    for p in _file_list():
        try:
            if p.suffix.lower() == ".csv":
                recs = pd.read_csv(p).to_dict("records")
            else:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
                recs = data.get("alerts", data.get("incidents", [])) if isinstance(data, dict) else data
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not read alert file %s: %s", p, exc)
            continue
        n0 = len(out)
        seen: set[str] = set()
        for r in recs:
            a = make_alert(r, "file")
            if a and a["key"] not in seen:                   # same file, same key twice -> one alert
                seen.add(a["key"])
                a["source"] = f"file:{p.name}"
                out.append(a)
        log.info("Alert file %s: %s alerts", p.name, len(out) - n0)
    return out


def derive_temp_alerts(sensors: dict, limit: float | None = None, min_minutes: int | None = None) -> list[dict]:
    """Runs of readings above `limit` (consecutive, gaps <= 2 steps) that last at least `min_minutes`."""
    limit = cfg.TEMP_ALERT_C if limit is None else limit
    min_minutes = cfg.ALERT_MIN_MINUTES if min_minutes is None else min_minutes
    step = pd.Timedelta(minutes=cfg.READING_STEP_MIN)
    out: list[dict] = []
    for asset, g in sensors.items():
        for sid, gg in g.groupby("sensor_id"):
            gg = gg.sort_values("timestamp")
            hot = gg["temperature_c"] > limit
            if not hot.any():
                continue
            new_run = (gg["timestamp"].diff() > step * 2) | (hot != hot.shift())
            run = new_run.cumsum()
            for _, r in gg[hot].groupby(run[hot]):
                t0, t1 = r["timestamp"].iloc[0], r["timestamp"].iloc[-1]
                dur = (t1 - t0).total_seconds() / 60 + cfg.READING_STEP_MIN
                if dur < min_minutes:
                    continue
                label, sev = TYPES["TEMP_ABOVE_8"]
                key = alert_key("TEMP_ABOVE_8", asset, t0)
                out.append({
                    "id": hashlib.md5(key.encode()).hexdigest()[:10], "key": key, "alert_id": None,
                    "type": "TEMP_ABOVE_8", "label": label, "severity": sev, "status": "closed", "asset_id": str(asset),
                    "sensor_id": str(sid), "start": t0.isoformat(), "end": (t1 + step).isoformat(),
                    "duration_min": round(dur, 1), "peak_c": round(float(r["temperature_c"].max()), 2),
                    "message": f"{asset}: {limit:g} °C exceeded for {dur:.0f} min (peak {r['temperature_c'].max():.1f} °C)",
                    "all_types": None, "source": "derived", "raw_type": "TEMP_ABOVE_8",
                })
    return out


def init(store) -> None:
    FILE[:] = load_files()
    DERIVED[:] = derive_temp_alerts(store.sensors) if cfg.ALERTS_DERIVED else []
    log.info("Alerts ready: %s from files, %s derived", len(FILE), len(DERIVED))


# --------------------------------------------------------------------------------------
# queries
# --------------------------------------------------------------------------------------
def _all() -> list[dict]:
    with _LOCK:
        live = list(LIVE.values())
    if live:        # a live alert replaces the file incident with the same key, or the same type + asset that overlaps it
        slack = pd.Timedelta(minutes=10)
        keys = {l["key"] for l in live}
        by_key: dict = {}
        for l in live:
            by_key.setdefault((l["type"], l["asset_id"]), []).append(pd.Timestamp(l["start"]))

        def dup(f):
            if f["key"] in keys:
                return True
            ts = by_key.get((f["type"], f["asset_id"]))
            if not ts:
                return False
            f0 = pd.Timestamp(f["start"]) - slack
            f1 = (pd.Timestamp(f["end"]) if f["end"] else pd.Timestamp(f["start"])) + slack
            return any(f0 <= t <= f1 for t in ts)
        files = [f for f in FILE if not dup(f)]
    else:
        files = FILE
    external = files + live
    covered = {a["type"] for a in external}
    return external + [a for a in DERIVED if a["type"] not in covered]


def list_alerts(types: list[str] | None = None, asset: str | None = None, source: str | None = None,
                since=None, until=None, limit: int = 500, status: list[str] | None = None,
                include_superseded: bool = False) -> list[dict]:
    """Newest first. `superseded` alerts are hidden unless include_superseded=True or status asks for them."""
    items = _all()
    want_status = {s for s in (status or []) if s in STATUSES}
    if want_status:
        items = [a for a in items if a["status"] in want_status]
    elif not include_superseded:
        items = [a for a in items if a["status"] != "superseded"]
    if types:
        want = {normalize_type(t) if t not in TYPES else t for t in types}
        items = [a for a in items if a["type"] in want]
    if asset:
        items = [a for a in items if a["asset_id"] == asset]
    if source:
        items = [a for a in items if a["source"].split(":")[0] == source]
    if since is not None:
        items = [a for a in items if pd.Timestamp(a["start"]) >= pd.Timestamp(since)]
    if until is not None:
        items = [a for a in items if pd.Timestamp(a["start"]) <= pd.Timestamp(until)]
    items.sort(key=lambda a: a["start"], reverse=True)
    return items[:limit]


def summary() -> dict:
    """Counts. `superseded` alerts are reported separately and are NOT part of total / critical / by_type."""
    items = _all()
    active = [a for a in items if a["status"] != "superseded"]
    by_type = {k: 0 for k in TYPES if k != "OTHER"}
    for a in active:
        by_type[a["type"]] = by_type.get(a["type"], 0) + 1
    by_source: dict[str, int] = {}
    for a in active:
        s = a["source"].split(":")[0]
        by_source[s] = by_source.get(s, 0) + 1
    return {
        "total": len(active), "critical": sum(a["severity"] == "critical" for a in active),
        "open": sum(a["status"] == "open" for a in active),
        "closed": sum(a["status"] == "closed" for a in active),
        "superseded": len(items) - len(active),
        "by_type": by_type, "by_source": by_source,
        "labels": {k: v[0] for k, v in TYPES.items()},
        "live_messages": STATS["live_messages"], "live_rejected": STATS["live_rejected"],
        "live_updates": STATS["live_updates"], "live_resets": STATS["live_resets"],
        "derived_types_active": sorted({a["type"] for a in DERIVED} - {a["type"] for a in FILE + list(LIVE.values())}),
    }
