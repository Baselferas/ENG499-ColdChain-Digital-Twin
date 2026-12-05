"""
Live feed (interface CSE-1 <-> CSE-3) - final version.

Subscribes to
  telemetry  coldchain/<asset_id>/<sensor_id>/telemetry   (all: coldchain/+/+/telemetry)      QoS 0
  alerts     coldchain/alerts/+   (cfg.MQTT_ALERT_TOPICS)                                       QoS 1
  replay     coldchain/system/replay   (retained JSON {state, cycle, sim_time, speed, loop})    QoS 1

Telemetry message (agreed with CSE-1), one JSON per reading:
    {"sensor_id": "TS-U07", "asset_id": "U07", "placement": "display_cabinet",
     "timestamp": "2025-06-05T10:25:00+03:00", "temperature_c": 4.1, "raw_temperature_c": 4.1,
     "humidity_pct": 52.0, "battery_pct": 71, "quality": "ok", "on_board": null}
A row with quality "gap" (or without temperature) means "unknown", NOT "normal": it is ignored here.
A vehicle reading (TS-V*) is only valid while on_board is true.

What the twin keeps in memory:
  LATEST   newest reading of every sensor              -> GET /sensors/latest
  SERIES   last readings per asset (ring buffer)       -> GET /sensors/series, and merged with the database
                                                          slice for the depot RSL
  CLOCK    newest message timestamp = the "live now" of the (accelerated) simulation
  REPLAY   last status message of CSE-1's replay (state, cycle, sim_time, speed, loop)

Replay loop (replay_mqtt.py --loop): the timestamps jump back at every cycle. When the `cycle` field of
coldchain/system/replay changes (or, as a fallback, when a telemetry timestamp is more than MQTT_REWIND_MIN
behind the live clock) the twin clears SERIES, LATEST, CLOCK and the live alerts, so charts start clean.
The two triggers never reset twice for the same cycle change.

The stream carries simulated time, so the live clock is the max message timestamp, not the wall clock.
The twin never writes to the database from here - CSE-1's loader owns the database.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict, deque

import pandas as pd

from . import alerts
from . import config as cfg

log = logging.getLogger("twin.mqtt")

LATEST: dict[str, dict] = {}
SERIES: dict[str, deque] = defaultdict(lambda: deque(maxlen=6000))   # asset -> (Timestamp, sensor_id, temp)
CLOCK: pd.Timestamp | None = None

# last replay status of CSE-1 (also returned by /health and /clock)
REPLAY: dict = {"state": None, "cycle": None, "sim_time": None, "speed": None, "loop": None,
                "received": False, "updated_at": None, "resets": 0, "last_reset": None}

_lock = threading.Lock()
_client = None
_rewind_reset_at: float | None = None      # monotonic time of the last telemetry-rewind reset (see _on_replay)
STATUS = {"enabled": cfg.MQTT_ENABLED, "connected": False, "messages": 0, "alert_messages": 0,
          "host": f"{cfg.MQTT_HOST}:{cfg.MQTT_PORT}", "last_error": None, "cycles": 1, "replay": REPLAY}


# --------------------------------------------------------------------------------------
# connection callbacks
# --------------------------------------------------------------------------------------
def _on_connect(client, userdata, *args):
    STATUS["connected"] = True
    topics = [(cfg.MQTT_TOPIC, 0)] + [(t, 1) for t in cfg.MQTT_ALERT_TOPICS] + [(cfg.MQTT_REPLAY_TOPIC, 1)]
    client.subscribe(topics)
    log.info("MQTT connected, subscribed to %s", [t for t, _ in topics])


def _on_disconnect(client, userdata, *args):
    STATUS["connected"] = False


# --------------------------------------------------------------------------------------
# reset (new replay cycle)
# --------------------------------------------------------------------------------------
def _reset(reason: str) -> None:
    """Forget everything that belongs to the previous replay cycle (readings, clock, live alerts)."""
    global CLOCK
    with _lock:
        SERIES.clear()
        LATEST.clear()
        CLOCK = None
        REPLAY["resets"] += 1
        REPLAY["last_reset"] = reason
        STATUS["cycles"] = REPLAY["resets"] + 1
    alerts.reset_live()
    log.info("Replay cycle change -> live state cleared (%s)", reason)


# --------------------------------------------------------------------------------------
# message handlers
# --------------------------------------------------------------------------------------
def _telemetry(p: dict) -> None:
    global CLOCK, _rewind_reset_at
    sid = p["sensor_id"]
    if str(p.get("quality")).lower() == "gap":                     # gap = unknown, not normal
        return
    # same rule as the batch pipeline: a vehicle reading is only valid while on board
    if str(sid).startswith("TS-V") and p.get("on_board") is not True:
        return
    if p.get("temperature_c") is None:
        return
    ts = pd.Timestamp(str(p.get("timestamp"))[:19])                # local time, offset dropped (+03:00)
    asset = str(p.get("asset_id"))
    temp = float(p["temperature_c"])
    clk = CLOCK
    if clk is not None and ts < clk - pd.Timedelta(minutes=cfg.MQTT_REWIND_MIN):   # replay --loop started a new cycle
        _reset(f"timestamps jumped back ({clk:%d %b %H:%M} -> {ts:%d %b %H:%M})")
        _rewind_reset_at = time.monotonic()
    with _lock:
        LATEST[sid] = {
            "asset_id": asset, "sensor_id": sid, "placement": p.get("placement"),
            "timestamp": ts.isoformat(), "temperature_c": temp,
            "quality": p.get("quality"), "battery_pct": p.get("battery_pct"), "source": "mqtt",
        }
        SERIES[asset].append((ts, sid, temp))
        if CLOCK is None or ts > CLOCK:
            CLOCK = ts
    STATUS["messages"] += 1


def _on_replay(p: dict) -> None:
    """coldchain/system/replay: {state: running|finished|stopped|offline, cycle, sim_time, speed, loop}."""
    global _rewind_reset_at
    new_cycle = p.get("cycle")
    old_cycle = REPLAY["cycle"]
    if new_cycle is not None and old_cycle is not None and new_cycle != old_cycle:
        # The telemetry-rewind check may have cleared the state a moment ago for this very cycle change.
        just_reset = _rewind_reset_at is not None and (time.monotonic() - _rewind_reset_at) < 30
        if just_reset:
            _rewind_reset_at = None
        else:
            _reset(f"replay cycle {old_cycle} -> {new_cycle}")
    with _lock:
        REPLAY["received"] = True
        REPLAY["state"] = p.get("state")
        if new_cycle is not None:                  # the "offline" last-will message carries no cycle: keep the old one
            REPLAY["cycle"] = new_cycle
        for k in ("sim_time", "speed", "loop"):
            if k in p:
                REPLAY[k] = p[k]
        REPLAY["updated_at"] = pd.Timestamp.now().isoformat(timespec="seconds")


def _is_alert_topic(topic: str) -> bool:
    if topic.startswith("coldchain/alerts/"):
        return True
    try:
        from paho.mqtt.client import topic_matches_sub
        return any(topic_matches_sub(t, topic) for t in cfg.MQTT_ALERT_TOPICS)
    except Exception:  # noqa: BLE001
        return False


def process_message(topic: str, payload: bytes | str) -> None:
    """Route one MQTT message (also used by the tests: no broker needed)."""
    try:
        raw = payload.decode("utf-8") if isinstance(payload, (bytes, bytearray)) else payload
        p = json.loads(raw)
        if topic == cfg.MQTT_REPLAY_TOPIC:
            _on_replay(p)
        elif topic.endswith("/telemetry"):
            _telemetry(p)
        elif _is_alert_topic(topic):
            if alerts.ingest_live(p, topic, default_start=CLOCK or pd.Timestamp.now()):
                STATUS["alert_messages"] += 1
        else:
            log.debug("Ignored message on %s", topic)
    except Exception as exc:  # noqa: BLE001
        STATUS["last_error"] = f"{topic}: {exc}"
        log.warning("Bad MQTT message on %s: %s", topic, exc)


def _on_message(client, userdata, msg):
    process_message(msg.topic, msg.payload)


# --------------------------------------------------------------------------------------
# start / stop / queries
# --------------------------------------------------------------------------------------
def start() -> None:
    global _client
    if not cfg.MQTT_ENABLED:
        return
    try:
        import paho.mqtt.client as mqtt

        try:
            _client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)       # paho-mqtt >= 2.0
        except AttributeError:
            _client = mqtt.Client()                                        # paho-mqtt 1.x
        if cfg.MQTT_USER:
            _client.username_pw_set(cfg.MQTT_USER, cfg.MQTT_PASSWORD)
        _client.on_connect, _client.on_disconnect, _client.on_message = _on_connect, _on_disconnect, _on_message
        _client.connect_async(cfg.MQTT_HOST, cfg.MQTT_PORT, keepalive=30)
        _client.loop_start()
    except Exception as exc:  # noqa: BLE001 - the API must still start without a broker
        STATUS["last_error"] = str(exc)
        log.warning("MQTT could not be started: %s", exc)


def stop() -> None:
    if _client is not None:
        _client.loop_stop()
        _client.disconnect()


def snapshot() -> list[dict]:
    with _lock:
        return sorted(LATEST.values(), key=lambda r: r["sensor_id"])


def clock() -> pd.Timestamp | None:
    return CLOCK


def replay_info() -> dict:
    """Replay status for /health, /clock and the dashboard (copy, safe to serialise)."""
    with _lock:
        return dict(REPLAY)


def live_slice(asset: str, t0, t1) -> pd.DataFrame:
    """Live readings of one asset in [t0, t1] (same columns as DataStore.slice_sensor)."""
    with _lock:
        rows = list(SERIES.get(str(asset), ()))
    if not rows:
        return pd.DataFrame(columns=["timestamp", "sensor_id", "temperature_c"])
    d = pd.DataFrame(rows, columns=["timestamp", "sensor_id", "temperature_c"])
    return d[(d["timestamp"] >= pd.Timestamp(t0)) & (d["timestamp"] <= pd.Timestamp(t1))].copy()


def series(asset: str, last_hours: float = 24.0) -> dict:
    """Live readings of one asset (last `last_hours` of simulated time) for the live chart."""
    with _lock:
        rows = list(SERIES.get(str(asset), ()))
        cycle, clk = REPLAY["cycle"], CLOCK
    if clk is not None:
        t0 = clk - pd.Timedelta(hours=last_hours)
        rows = [r for r in rows if r[0] >= t0]
    return {"asset_id": str(asset), "cycle": cycle, "live_clock": None if clk is None else clk.isoformat(),
            "series": [{"timestamp": t.isoformat(), "sensor_id": s, "temperature_c": round(v, 2)} for t, s, v in rows]}


def live_assets() -> list[str]:
    with _lock:
        return sorted(k for k, v in SERIES.items() if v)
