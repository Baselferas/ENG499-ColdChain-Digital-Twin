"""
BACKUP for the demo when CSE-1's replay is not running: publishes one simulated day from the local CSV to MQTT in the
agreed (final) CSE-1 formats, speed-up adjustable:

  telemetry  coldchain/<asset>/<sensor>/telemetry
  alerts     coldchain/alerts/<asset>   {alert_id, incident_type, severity, ..., status: open | closed}
             (open when a sensor has been above 8 C for 6 readings, closed when it is back below)
  replay     coldchain/system/replay    retained {state, cycle, sim_time, speed, loop}

    python -m backend.demo_publisher --start 2025-06-05T00:00 --hours 24 --speed 1440 --host localhost
    python -m backend.demo_publisher --start 2025-07-15T00:00 --hours 24 --speed 1440 --loop      # repeat, cycle 1, 2, 3 ...
(speed 1440 = one simulated day per minute).  Needs a broker (e.g. Mosquitto) and `pip install paho-mqtt`.
Backend side:  MQTT_ENABLED=1 MQTT_HOST=<same host>
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import config as cfg
from . import prepare_sensor_data as prep
from .data_store import _find_sensor_csv, _read_sensor_csv, to_naive

MIN_RUN = 6          # readings above the limit before the alert opens (30 min)


def _alert(asset, sensor, start, end, peak, status, idx):
    mins = int((end - start).total_seconds() / 60) + cfg.READING_STEP_MIN
    return {"alert_id": f"ALT-{start:%Y%m%d}-{asset}-{idx:04d}", "incident_type": "temp_above_8c",
            "severity": "critical", "asset_id": asset, "sensor_id": sensor, "placement": None,
            "start_timestamp": start.isoformat() + "+03:00", "end_timestamp": end.isoformat() + "+03:00",
            "duration_min": mins, "peak_temperature_c": round(float(peak), 2),
            "message": f"Temperature above {cfg.TEMP_ALERT_C:g} C for {mins} min (peak {peak:.1f} C)", "status": status}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-06-05T00:00")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--speed", type=float, default=1440)
    ap.add_argument("--host", default=cfg.MQTT_HOST)
    ap.add_argument("--port", type=int, default=cfg.MQTT_PORT)
    ap.add_argument("--loop", action="store_true", help="repeat the day until Ctrl+C (replay cycle 1, 2, 3 ...)")
    a = ap.parse_args()
    import paho.mqtt.client as mqtt

    df = _read_sensor_csv(_find_sensor_csv())
    df["timestamp"] = to_naive(df["timestamp"])
    t0 = pd.Timestamp(a.start)
    df = df[(df["timestamp"] >= t0) & (df["timestamp"] < t0 + pd.Timedelta(hours=a.hours))]
    df = prep.apply_basic_filters(df, {}).sort_values("timestamp")
    if "asset_id" not in df.columns:
        df["asset_id"] = df["sensor_id"].str.replace("TS-", "", regex=False)
    try:
        cl = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    except AttributeError:
        cl = mqtt.Client()
    cl.will_set(cfg.MQTT_REPLAY_TOPIC, json.dumps({"state": "offline"}), qos=1, retain=True)
    cl.connect(a.host, a.port)
    cl.loop_start()

    def status(state, cycle, sim=None):
        cl.publish(cfg.MQTT_REPLAY_TOPIC, json.dumps({"state": state, "cycle": cycle, "sim_time": None if sim is None else pd.Timestamp(sim).isoformat() + "+03:00",
                                                      "speed": a.speed, "loop": a.loop}), qos=1, retain=True)

    cycle = 0
    try:
        while True:
            cycle += 1
            status("running", cycle, t0)
            run: dict[str, dict] = {}                       # sensor -> {n, start, peak, opened, idx}
            idx, n, prev = 0, 0, None
            for ts, g in df.groupby("timestamp"):
                if prev is not None:
                    time.sleep(max((ts - prev).total_seconds() / a.speed, 0))
                prev = ts
                for r in g.itertuples(index=False):
                    veh = r.sensor_id.startswith("TS-V")
                    msg = {"sensor_id": r.sensor_id, "asset_id": r.asset_id, "placement": None,
                           "timestamp": ts.isoformat() + "+03:00", "temperature_c": float(r.clean_c),
                           "raw_temperature_c": float(r.clean_c), "humidity_pct": None, "battery_pct": None,
                           "quality": "ok", "on_board": True if veh else None}
                    cl.publish(f"coldchain/{r.asset_id}/{r.sensor_id}/telemetry", json.dumps(msg), qos=1)
                    n += 1
                    st = run.setdefault(r.sensor_id, {"n": 0, "start": None, "peak": 0.0, "opened": False, "idx": 0, "last": ts})
                    if r.clean_c > cfg.TEMP_ALERT_C:
                        if st["n"] == 0:
                            st["start"], st["peak"] = ts, r.clean_c
                        st["n"] += 1
                        st["peak"], st["last"] = max(st["peak"], r.clean_c), ts
                        if st["n"] >= MIN_RUN and not st["opened"]:
                            idx += 1
                            st["opened"], st["idx"] = True, idx
                            cl.publish(f"coldchain/alerts/{r.asset_id}", json.dumps(_alert(r.asset_id, r.sensor_id, st["start"], ts, st["peak"], "open", idx)), qos=1)
                    else:
                        if st["opened"]:
                            cl.publish(f"coldchain/alerts/{r.asset_id}", json.dumps(_alert(r.asset_id, r.sensor_id, st["start"], st["last"], st["peak"], "closed", st["idx"])), qos=1)
                        st.update(n=0, opened=False)
            for sid, st in run.items():                      # end of the day: close what is still open
                if st["opened"]:
                    asset = sid.replace("TS-", "")
                    cl.publish(f"coldchain/alerts/{asset}", json.dumps(_alert(asset, sid, st["start"], st["last"], st["peak"], "closed", st["idx"])), qos=1)
            print(f"cycle {cycle}: {n} messages published")
            status("finished" if not a.loop else "running", cycle, t0 + pd.Timedelta(hours=a.hours))
            if not a.loop:
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        status("stopped", cycle)
    cl.loop_stop()


if __name__ == "__main__":
    main()
