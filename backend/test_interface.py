"""
Offline test of the CSE-1 interface (no broker, no database needed):

    python -m backend.test_interface

Checks: incident_events.csv loading, alert status (open / closed / superseded), matching by
asset_id + incident_type + start_timestamp (alert_id restarts are harmless), replay cycle reset, gap / on_board rules.
"""
from __future__ import annotations

import json

import pandas as pd

from . import alerts, mqtt_live
from . import config as cfg


def msg(asset="U02", typ="cabinet_failure", start="2025-07-15T05:00:00+03:00", end="2025-07-15T07:00:00+03:00",
        status="open", aid="ALT-20250715-U02-0003", dur=120, peak=8.98, sensor=None):
    return {"alert_id": aid, "incident_type": typ, "severity": "critical", "asset_id": asset,
            "sensor_id": sensor or f"TS-{asset}", "placement": "display_cabinet", "start_timestamp": start,
            "end_timestamp": end, "duration_min": dur, "peak_temperature_c": peak, "message": "m", "status": status}


def send(asset, p):
    mqtt_live.process_message(f"coldchain/alerts/{asset}", json.dumps(p))


def tele(sensor="TS-U02", asset="U02", ts="2025-07-15T05:00:00+03:00", t=5.0, **kw):
    p = {"sensor_id": sensor, "asset_id": asset, "placement": "display_cabinet", "timestamp": ts,
         "temperature_c": t, "quality": "ok", "on_board": None}
    p.update(kw)
    mqtt_live.process_message(f"coldchain/{asset}/{sensor}/telemetry", json.dumps(p))


def live():
    return list(alerts.LIVE.values())


def check(cond, text):
    print(("PASS " if cond else "FAIL ") + text)
    if not cond:
        raise SystemExit(1)


def main():
    # ---- 1. files --------------------------------------------------------------------------------
    files = alerts.load_files()
    names = {a["source"] for a in files}
    check(len(files) in (5268,) or len(files) > 0, f"files loaded: {len(files)} alerts from {sorted(names)}")
    if any(p.name == "incident_events.csv" for p in alerts._file_list()):
        check(not any("detected_incidents" in n for n in names), "detected_incidents.csv skipped when incident_events.csv exists")
        check(len(files) == 5268, "incident_events.csv: 5,268 merged events")
        check(all(a["type"] != "OTHER" for a in files), "primary_type recognised for every event (no 'Other')")
        cr = [a for a in files if a["sensor_id"] and "+" in a["sensor_id"]]
        check(bool(cr) and all(len(set(a["sensor_id"].split("+"))) == len(a["sensor_id"].split("+")) for a in cr),
              f"composite sensor ids ({len(cr)}) kept and de-duplicated, e.g. {cr[0]['sensor_id']}")
        check(files[0]["duration_min"] == 20, "duration_min of the file is used (not end - start)")

    # ---- 2. open -> closed, alert_id restart -------------------------------------------------------
    alerts.reset_live()
    send("U02", msg(status="open", end="2025-07-15T07:00:00+03:00", dur=120))
    check(len(live()) == 1 and live()[0]["status"] == "open", "open alert is stored as active")
    send("U02", msg(status="closed", end="2025-07-15T07:40:00+03:00", dur=160, peak=9.4, aid="ALT-20250715-U02-0001"))
    check(len(live()) == 1, "closed matched the open alert by asset+type+start (different alert_id)")
    a = live()[0]
    check(a["status"] == "closed" and a["duration_min"] == 160 and a["peak_c"] == 9.4 and a["end"].endswith("07:40:00"),
          "closed updated end, duration and peak")
    send("U02", msg(status="open"))
    check(live()[0]["status"] == "closed", "stale 'open' after 'closed' is ignored")

    # ---- 3. superseded -----------------------------------------------------------------------------
    alerts.reset_live()
    send("U02", msg(status="open", start="2025-07-15T05:00:00+03:00", aid="A1"))                       # 8.5 C alert
    send("U02", msg(status="superseded", start="2025-07-15T05:00:00+03:00", aid="A1"))
    send("U02", msg(status="open", start="2025-07-15T05:55:00+03:00", end="2025-07-15T06:55:00+03:00", dur=60, aid="A2"))   # 9.5 C alert
    check(len(live()) == 2, "superseded + its replacement are two alerts")
    check([x["status"] for x in alerts.list_alerts()] == ["open"], "default list hides superseded")
    check(len(alerts.list_alerts(include_superseded=True)) == 2, "include_superseded shows both")
    check(len(alerts.list_alerts(status=["superseded"])) == 1, "status=superseded filter")
    sm = alerts.summary()
    live_n = [x for x in alerts._all() if x["source"] == "mqtt"]
    check(sm["superseded"] == 1 and len([x for x in live_n if x["status"] != "superseded"]) == 1, "summary counts superseded separately")
    send("U02", msg(status="closed", start="2025-07-15T05:00:00+03:00", end="2025-07-15T07:30:00+03:00", dur=150, aid="A1"))
    check([x for x in live() if x["alert_id"] == "A1"][0]["status"] == "superseded", "closed after superseded stays superseded")

    # ---- 4. door_left_open once as closed, cold-room composite id ----------------------------------
    alerts.reset_live()
    send("U07", msg(asset="U07", typ="door_left_open", status="closed", start="2025-07-15T09:00:00+03:00", end="2025-07-15T09:30:00+03:00", dur=35))
    check(live()[0]["status"] == "closed" and live()[0]["type"] == "DOOR_OPEN", "door_left_open arrives once, as closed")
    send("DEPOT_COLDROOM", msg(asset="DEPOT_COLDROOM", typ="refrigeration_failure", status="open", sensor="TS-CR-1+TS-CR-2"))
    check(any(x["sensor_id"] == "TS-CR-1+TS-CR-2" for x in live()), "cold room sensor_id TS-CR-1+TS-CR-2 handled")

    # ---- 5. replay cycle reset ---------------------------------------------------------------------
    mqtt_live._reset("test setup")
    r0 = mqtt_live.REPLAY["resets"]
    mqtt_live.process_message(cfg.MQTT_REPLAY_TOPIC, json.dumps({"state": "running", "cycle": 1, "sim_time": "2025-07-15T00:00:00+03:00", "speed": 1440.0, "loop": True}))
    tele(ts="2025-07-15T10:00:00+03:00")
    tele(ts="2025-07-15T22:00:00+03:00")
    send("U02", msg(status="open"))
    check(mqtt_live.clock() == pd.Timestamp("2025-07-15T22:00") and len(mqtt_live.SERIES["U02"]) == 2 and len(live()) == 1, "cycle 1 data buffered")
    mqtt_live.process_message(cfg.MQTT_REPLAY_TOPIC, json.dumps({"state": "running", "cycle": 1, "sim_time": "2025-07-15T22:05:00+03:00"}))
    check(len(mqtt_live.SERIES["U02"]) == 2, "same cycle: nothing cleared")
    mqtt_live.process_message(cfg.MQTT_REPLAY_TOPIC, json.dumps({"state": "running", "cycle": 2, "sim_time": "2025-07-15T00:00:00+03:00"}))
    check(not mqtt_live.SERIES and not mqtt_live.LATEST and mqtt_live.clock() is None and not live(), "cycle change clears SERIES, LATEST, clock and live alerts")
    check(mqtt_live.replay_info()["cycle"] == 2 and mqtt_live.replay_info()["resets"] == r0 + 1, "REPLAY holds new cycle, one reset")
    tele(ts="2025-07-15T00:05:00+03:00")
    mqtt_live.process_message(cfg.MQTT_REPLAY_TOPIC, json.dumps({"state": "offline"}))
    check(mqtt_live.replay_info()["state"] == "offline" and mqtt_live.replay_info()["cycle"] == 2 and len(mqtt_live.SERIES["U02"]) == 1,
          "offline last-will keeps cycle and data")

    # telemetry rewind first, replay message afterwards -> still only ONE reset
    tele(ts="2025-07-15T20:00:00+03:00")
    tele(ts="2025-07-15T00:00:00+03:00")
    n = mqtt_live.replay_info()["resets"]
    check(len(mqtt_live.SERIES["U02"]) == 1, "timestamps jumping back also clears the buffer (fallback)")
    mqtt_live.process_message(cfg.MQTT_REPLAY_TOPIC, json.dumps({"state": "running", "cycle": 3}))
    check(mqtt_live.replay_info()["resets"] == n and len(mqtt_live.SERIES["U02"]) == 1, "late replay message does not reset a second time")

    # ---- 6. data rules -----------------------------------------------------------------------------
    mqtt_live._reset("rules")
    tele(ts="2025-07-15T10:00:00+03:00", quality="gap", t=None)
    tele(sensor="TS-V1", asset="V1", ts="2025-07-15T10:00:00+03:00", on_board=False)
    tele(sensor="TS-V1", asset="V1", ts="2025-07-15T10:05:00+03:00", on_board=True)
    tele(ts="2025-07-15T10:00:00+03:00", quality="gap", t=7.0)
    check(len(mqtt_live.snapshot()) == 1 and mqtt_live.snapshot()[0]["sensor_id"] == "TS-V1", "gap rows and off-board vehicle readings ignored")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
