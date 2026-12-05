"""
CSE-1 Incident detection and MQTT alert publisher (final version, Weeks 5-7).

Five incident rules, identical in BATCH mode and in LIVE mode:

  1. temp_above_8c                 all sensors (vans: on_board only): temperature_c > 8.0 C
                                   for >= 3 readings in a row (15 min)
  2. door_left_open                display cabinets + cold-room front sensor: rise >= 1.5 C above the
                                   median of the previous 6 readings, above 7.5 C (cabinet) / 5.5 C
                                   (cold room), and back under 6.5 C / 5.0 C after 15..90 min
  3. van_loaded_without_precooling vans: when a trip starts (on_board becomes true) the first reading is
                                   > 8.0 C and >= 3 of the first 6 readings (30 min) are > 8.0 C
  4. cabinet_failure               display cabinets: > 9.5 C for >= 60 min, or > 8.5 C for >= 120 min
  5. refrigeration_failure         cold room: TS-CR-1 AND TS-CR-2 > 7.0 C for >= 30 min;
                                   vans: more than 30 min after trip start, > 10.0 C for >= 30 min

Modes:
  python incident_detector.py --batch                  scan the cleaned file, write the incident list
  python incident_detector.py --batch --publish-batch  ... and publish every incident as an alert
  python incident_detector.py --live                   subscribe to telemetry, publish alerts in real time

Live alerts (topic coldchain/alerts/<asset_id>, QoS 1, retain off) carry the field "status":
  "open"        the rule was just met (early warning; end/duration are the values so far)
  "closed"      the incident is over; start/end/duration/peak are final (same alert_id as the open alert)
  "superseded"  an open cabinet alert was replaced by a more severe one (8.5 C / 120 min -> 9.5 C / 60 min)
door_left_open is sent once, as "closed", after the temperature has recovered.
The list of "closed" live alerts is the same as the batch list (checked by test_consistency.py).
"""
import argparse
from collections import defaultdict, deque
import json
import os
import time

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt

import message_format as mf

OUT_INCIDENTS_CSV = os.path.join("output_clean", "detected_incidents.csv")
OUT_SUMMARY_MD = os.path.join("output_clean", "incident_summary.md")
ALERT_TOPIC_FMT = "coldchain/alerts/%s"


def make_client(client_id):
    try:
        return mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    except AttributeError:
        return mqtt.Client(client_id=client_id)


def make_alert_payload(idx, inc_type, severity, asset_id, sensor_id, placement,
                       start_ts, end_ts, duration_min, peak_temp, message):
    day_tag = str(start_ts)[:10].replace("-", "")
    return {
        "alert_id": "ALT-%s-%s-%04d" % (day_tag, asset_id, idx),
        "incident_type": inc_type,
        "severity": severity,
        "asset_id": asset_id,
        "sensor_id": sensor_id,
        "placement": placement,
        "start_timestamp": start_ts,
        "end_timestamp": end_ts,
        "duration_min": int(duration_min),
        "peak_temperature_c": round(float(peak_temp), 2) if peak_temp is not None else None,
        "message": message,
    }


def _extract_runs(mask, ts_series, temp_series, min_slots):
    """Find contiguous True runs in boolean mask lasting at least min_slots (5 min each)."""
    runs = []
    in_run = False
    start_i = 0
    n = len(mask)
    for i in range(n):
        if mask[i] and not in_run:
            in_run = True
            start_i = i
        elif not mask[i] and in_run:
            in_run = False
            length = i - start_i
            if length >= min_slots:
                runs.append((start_i, i - 1))
    if in_run:
        length = n - start_i
        if length >= min_slots:
            runs.append((start_i, n - 1))
    out = []
    for s_i, e_i in runs:
        dur = (e_i - s_i + 1) * 5
        peak = float(np.nanmax(temp_series[s_i:e_i + 1]))
        out.append((ts_series[s_i], ts_series[e_i], dur, peak))
    return out


# ---------------------------------------------------------------------------
# BATCH DETECTION ON FULL CLEANED DATASET
# ---------------------------------------------------------------------------
def detect_all_batch(df):
    """Run all 5 rules across the cleaned DataFrame and return a DataFrame of incidents."""
    df = df.copy()
    df["dtime"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["sensor_id", "dtime"]).reset_index(drop=True)
    df["iso_ts"] = df["dtime"].dt.strftime("%Y-%m-%dT%H:%M:%S") + mf.TZ_SUFFIX
    df["on_board_bool"] = df["on_board"].map(mf._bool_or_none)

    incidents = []

    # --- Per-sensor rules ---
    for sid, g in df.groupby("sensor_id", sort=True):
        g = g.reset_index(drop=True)
        asset_id = g["asset_id"].iloc[0]
        placement = g["placement"].iloc[0]
        ts = g["iso_ts"].to_numpy()
        temp = g["temperature_c"].to_numpy(dtype=float)
        valid = ~np.isnan(temp)

        if placement == "vehicle_reefer":
            onb = g["on_board_bool"].fillna(False).to_numpy(dtype=bool)
            active = valid & onb
        else:
            onb = np.ones(len(g), dtype=bool)
            active = valid

        # 1. temp_above_8c: > 8.0 C for >= 15 min (3 slots) while active
        m_high8 = active & (temp > 8.0)
        for s_ts, e_ts, dur, peak in _extract_runs(m_high8, ts, temp, min_slots=3):
            incidents.append({
                "asset_id": asset_id,
                "sensor_id": sid,
                "placement": placement,
                "type": "temp_above_8c",
                "severity": "warning" if peak <= 10.0 else "critical",
                "start": s_ts,
                "end": e_ts,
                "duration_min": dur,
                "peak_temp_c": round(peak, 2),
                "details": "Temperature exceeded 8.0 C for %d min (peak %.2f C)" % (dur, peak),
            })

        # 2. door_left_open: display_cabinet or cold_room_front rapid rise + recovery in 15..90 min
        if placement in ("display_cabinet", "cold_room_front"):
            thresh = 7.5 if placement == "display_cabinet" else 5.5
            recov = 6.5 if placement == "display_cabinet" else 5.0
            # Baseline: rolling median of previous 30 min (6 slots) shifted by 1
            s_temp = pd.Series(temp)
            base = s_temp.shift(1).rolling(6, min_periods=2).median().to_numpy()
            excursion = valid & (temp > thresh) & ((temp - base) >= 1.5)
            # Expand excursion to contiguous slots where temp stays above recovery threshold
            above_rec = valid & (temp > recov)
            for s_i, e_i in _find_candidate_blocks(above_rec):
                dur = (e_i - s_i + 1) * 5
                # Must contain a sharp rise (excursion) and recover within 15..90 min
                if 15 <= dur <= 90 and np.any(excursion[s_i:e_i + 1]):
                    peak = float(np.nanmax(temp[s_i:e_i + 1]))
                    incidents.append({
                        "asset_id": asset_id,
                        "sensor_id": sid,
                        "placement": placement,
                        "type": "door_left_open",
                        "severity": "warning",
                        "start": ts[s_i],
                        "end": ts[e_i],
                        "duration_min": dur,
                        "peak_temp_c": round(peak, 2),
                        "details": "Door left open: rapid warming to %.2f C, recovered after %d min" % (peak, dur),
                    })

        # 3. van_loaded_without_precooling: vehicle trip starts with temp > 8.0 C for >= 15 min
        if placement == "vehicle_reefer":
            trip_start = onb & (~np.roll(onb, 1))
            trip_start[0] = onb[0]
            for idx_start in np.where(trip_start)[0]:
                # Check first 6 slots (30 min) of trip
                end_win = min(idx_start + 6, len(g))
                seg_t = temp[idx_start:end_win]
                seg_onb = onb[idx_start:end_win]
                hot_slots = (~np.isnan(seg_t)) & seg_onb & (seg_t > 8.0)
                if np.sum(hot_slots) >= 3 and (not np.isnan(temp[idx_start])) and temp[idx_start] > 8.0:
                    # Find when it finally cools <= 8.0 C or trip ends
                    k = idx_start
                    while k < len(g) and onb[k] and (np.isnan(temp[k]) or temp[k] > 8.0):
                        k += 1
                    end_i = max(idx_start, k - 1)
                    dur = (end_i - idx_start + 1) * 5
                    peak = float(np.nanmax(temp[idx_start:end_i + 1]))
                    incidents.append({
                        "asset_id": asset_id,
                        "sensor_id": sid,
                        "placement": placement,
                        "type": "van_loaded_without_precooling",
                        "severity": "critical",
                        "start": ts[idx_start],
                        "end": ts[end_i],
                        "duration_min": dur,
                        "peak_temp_c": round(peak, 2),
                        "details": "Vehicle %s loaded without pre-cooling (start %.2f C, >8 C for %d min)" % (
                            asset_id, temp[idx_start], dur),
                    })

        # 4. cabinet_failure: display_cabinet > 9.5 C for >= 60 min (12 slots)
        #    OR > 8.5 C for >= 120 min (24 slots)
        if placement == "display_cabinet":
            m_cab_crit = valid & (temp > 9.5)
            crit_runs = _extract_runs(m_cab_crit, ts, temp, min_slots=12)
            for s_ts, e_ts, dur, peak in crit_runs:
                incidents.append({
                    "asset_id": asset_id,
                    "sensor_id": sid,
                    "placement": placement,
                    "type": "cabinet_failure",
                    "severity": "critical",
                    "start": s_ts,
                    "end": e_ts,
                    "duration_min": dur,
                    "peak_temp_c": round(peak, 2),
                    "details": "Display cabinet failure: sustained >9.5 C for %d min (peak %.2f C)" % (dur, peak),
                })
            # Also check prolonged > 8.5 C for >= 120 min if not already covered
            m_cab_warn = valid & (temp > 8.5)
            for s_ts, e_ts, dur, peak in _extract_runs(m_cab_warn, ts, temp, min_slots=24):
                if not any(s_ts <= cs and ce <= e_ts for cs, ce, _, _ in crit_runs):
                    note = " (note: TS-U07 sensor drift)" if sid == "TS-U07" else ""
                    incidents.append({
                        "asset_id": asset_id,
                        "sensor_id": sid,
                        "placement": placement,
                        "type": "cabinet_failure",
                        "severity": "critical",
                        "start": s_ts,
                        "end": e_ts,
                        "duration_min": dur,
                        "peak_temp_c": round(peak, 2),
                        "details": "Display cabinet failure: sustained >8.5 C for %d min (peak %.2f C)%s" % (
                            dur, peak, note),
                    })

        # 5a. refrigeration_failure (Vehicles mid-trip: > 10.0 C for >= 30 min after first 30 min of trip)
        if placement == "vehicle_reefer":
            # Build mask for slots at least 30 min (6 slots) into an active trip
            mid_trip = np.zeros(len(g), dtype=bool)
            run_onb = 0
            for i in range(len(g)):
                if onb[i]:
                    run_onb += 1
                    if run_onb > 6:
                        mid_trip[i] = True
                else:
                    run_onb = 0
            m_veh_fail = valid & mid_trip & (temp > 10.0)
            for s_ts, e_ts, dur, peak in _extract_runs(m_veh_fail, ts, temp, min_slots=6):
                incidents.append({
                    "asset_id": asset_id,
                    "sensor_id": sid,
                    "placement": placement,
                    "type": "refrigeration_failure",
                    "severity": "critical",
                    "start": s_ts,
                    "end": e_ts,
                    "duration_min": dur,
                    "peak_temp_c": round(peak, 2),
                    "details": "Vehicle %s reefer failure in transit: >10.0 C for %d min (peak %.2f C)" % (
                        asset_id, dur, peak),
                })

    # 5b. refrigeration_failure (Depot Cold Room: BOTH TS-CR-1 and TS-CR-2 > 7.0 C for >= 30 min)
    cr = df[df["asset_id"] == "DEPOT_COLDROOM"].pivot(index="iso_ts", columns="sensor_id", values="temperature_c")
    if "TS-CR-1" in cr.columns and "TS-CR-2" in cr.columns:
        cr = cr.sort_index()
        both_hot = (cr["TS-CR-1"] > 7.0) & (cr["TS-CR-2"] > 7.0)
        cr_max = cr[["TS-CR-1", "TS-CR-2"]].max(axis=1).to_numpy()
        for s_ts, e_ts, dur, peak in _extract_runs(both_hot.to_numpy(), cr.index.to_numpy(), cr_max, min_slots=6):
            incidents.append({
                "asset_id": "DEPOT_COLDROOM",
                "sensor_id": "TS-CR-1+TS-CR-2",
                "placement": "cold_room",
                "type": "refrigeration_failure",
                "severity": "critical",
                "start": s_ts,
                "end": e_ts,
                "duration_min": dur,
                "peak_temp_c": round(peak, 2),
                "details": "Depot cold room refrigeration failure: both sensors >7.0 C for %d min (peak %.2f C)" % (
                    dur, peak),
            })

    out_df = pd.DataFrame(incidents)
    if not out_df.empty:
        out_df = out_df.sort_values(["start", "asset_id", "type"]).reset_index(drop=True)
    return out_df


def _find_candidate_blocks(mask):
    blocks = []
    in_b = False
    s = 0
    for i, val in enumerate(mask):
        if val and not in_b:
            in_b = True
            s = i
        elif not val and in_b:
            in_b = False
            blocks.append((s, i - 1))
    if in_b:
        blocks.append((s, len(mask) - 1))
    return blocks


# ---------------------------------------------------------------------------
# STREAMING ENGINE (used by LIVE mode; same rules as the batch code above)
# ---------------------------------------------------------------------------
NAN = float("nan")


def _isnan(x):
    return x is None or x != x


class _Run:
    """A run of consecutive readings that satisfy a condition."""
    __slots__ = ("start", "last", "n", "peak", "uid", "opened", "crit_seen")

    def __init__(self, ts, temp):
        self.start, self.last, self.n, self.peak = ts, ts, 0, temp
        self.uid, self.opened, self.crit_seen = None, False, False

    def add(self, ts, temp):
        self.last = ts
        self.n += 1
        if not _isnan(temp) and (_isnan(self.peak) or temp > self.peak):
            self.peak = temp


class SensorState:
    """All rule state of one sensor. Reading order must be increasing in time."""

    def __init__(self, sid, asset_id, placement):
        self.sid, self.asset_id, self.placement = sid, asset_id, placement
        self.is_vehicle = (placement == "vehicle_reefer")
        self.reset()

    def reset(self):
        self.n = 0
        self.last_ts = None
        self.prev = deque(maxlen=6)      # previous 6 temperatures (NaN for gaps), baseline of rule 2
        self.prev_onb = False
        self.r1 = None                   # rule 1 run
        self.r2 = None                   # rule 2 block above the recovery level
        self.trips = []                  # rule 3 trips being evaluated
        self.crit = None                 # rule 4 run > 9.5 C
        self.warn = None                 # rule 4 run > 8.5 C
        self.run_onb = 0                 # rule 5a: consecutive on-board readings
        self.r5a = None


class StreamEngine:
    """Applies the five rules reading by reading. emit(event) is called for every alert event."""

    def __init__(self, emit):
        self.emit = emit
        self.state = {}
        self.cr_buf = {}                 # cold room: timestamp -> {sensor_id: temp}
        self.cr_run = None
        self.cr_last_ts = None
        self._uid = 0

    # ---- helpers
    def _new_uid(self):
        self._uid += 1
        return self._uid

    def _ev(self, kind, st_or_none, itype, severity, start, end, dur, peak, message, uid,
            asset_id=None, sensor_id=None, placement=None):
        st = st_or_none
        self.emit({
            "event": kind, "uid": uid, "type": itype, "severity": severity,
            "asset_id": asset_id or st.asset_id, "sensor_id": sensor_id or st.sid,
            "placement": placement or st.placement, "start": start, "end": end,
            "duration_min": int(dur), "peak_temp_c": None if _isnan(peak) else round(float(peak), 2),
            "message": message})

    # ---- public API
    def process(self, m):
        """m: telemetry message (dict in the agreed format)."""
        sid = m["sensor_id"]
        st = self.state.get(sid)
        if st is None:
            st = self.state[sid] = SensorState(sid, m["asset_id"], m["placement"])
        ts = m["timestamp"]
        if st.last_ts is not None:
            if ts == st.last_ts:
                return                       # repeated message, ignore
            if ts < st.last_ts:              # time jumped back: replay loop started again
                self.finish_sensor(st)
                st.reset()
        st.last_ts = ts
        temp = m.get("temperature_c")
        temp = NAN if temp is None else float(temp)
        onb = m.get("on_board")
        valid = not _isnan(temp)
        if st.is_vehicle:
            onb_b = bool(onb) if onb is not None else False
            active = valid and onb_b
        else:
            onb_b, active = True, valid

        self._rule1(st, ts, temp, active)
        if st.placement in ("display_cabinet", "cold_room_front"):
            self._rule2(st, ts, temp, valid)
        if st.is_vehicle:
            self._rule3(st, ts, temp, valid, onb_b)
        if st.placement == "display_cabinet":
            self._rule4(st, ts, temp, valid)
        if st.is_vehicle:
            self._rule5a(st, ts, temp, valid, onb_b)
        if st.asset_id == "DEPOT_COLDROOM":
            self._rule5b(st, ts, temp)
        st.prev.append(temp)
        st.prev_onb = onb_b
        st.n += 1

    def finish(self):
        """Close everything that is still open (end of data)."""
        for st in self.state.values():
            self.finish_sensor(st)
        self._cr_finish()

    # ---- rule 1
    def _rule1(self, st, ts, temp, active):
        hot = active and temp > 8.0
        r = st.r1
        if hot:
            if r is None:
                r = st.r1 = _Run(ts, temp)
            r.add(ts, temp)
            if r.n >= 3 and not r.opened:
                r.opened, r.uid = True, self._new_uid()
                self._ev("open", st, "temp_above_8c", "warning" if r.peak <= 10 else "critical",
                         r.start, ts, 15, r.peak,
                         "%s above 8.0 C for >= 15 min (now %.2f C)" % (st.asset_id, temp), r.uid)
        elif r is not None:
            self._close_r1(st)

    def _close_r1(self, st):
        r = st.r1
        st.r1 = None
        if r is not None and r.n >= 3:
            dur = r.n * 5
            self._ev("close", st, "temp_above_8c", "warning" if r.peak <= 10 else "critical",
                     r.start, r.last, dur, r.peak,
                     "Temperature exceeded 8.0 C for %d min (peak %.2f C)" % (dur, r.peak),
                     r.uid or self._new_uid())

    # ---- rule 2
    def _rule2(self, st, ts, temp, valid):
        thresh = 7.5 if st.placement == "display_cabinet" else 5.5
        recov = 6.5 if st.placement == "display_cabinet" else 5.0
        vals = [x for x in st.prev if not _isnan(x)]
        base = float(np.median(vals)) if len(vals) >= 2 else NAN
        exc = valid and temp > thresh and (temp - base) >= 1.5
        if valid and temp > recov:
            if st.r2 is None:
                st.r2 = _Run(ts, temp)
                st.r2.opened = False         # 'opened' used as "has a sharp rise"
            st.r2.add(ts, temp)
            if exc:
                st.r2.opened = True
        elif st.r2 is not None:
            self._close_r2(st)

    def _close_r2(self, st):
        r = st.r2
        st.r2 = None
        if r is None:
            return
        dur = r.n * 5
        if 15 <= dur <= 90 and r.opened:
            self._ev("close", st, "door_left_open", "warning", r.start, r.last, dur, r.peak,
                     "Door left open: rapid warming to %.2f C, recovered after %d min" % (r.peak, dur),
                     self._new_uid())

    # ---- rule 3
    def _rule3(self, st, ts, temp, valid, onb_b):
        if onb_b and not st.prev_onb:
            if valid and temp > 8.0:
                st.trips.append({"idx": st.n, "start": ts, "hot": 0, "scan": True, "scan_n": 0,
                                 "last": ts, "peak": temp, "opened": False, "uid": None})
        keep = []
        for tr in st.trips:
            off = st.n - tr["idx"]
            if off <= 5 and valid and onb_b and temp > 8.0:
                tr["hot"] += 1
            if tr["scan"]:
                if onb_b and (not valid or temp > 8.0):
                    tr["scan_n"] += 1
                    tr["last"] = ts
                    if valid and temp > tr["peak"]:
                        tr["peak"] = temp
                else:
                    tr["scan"] = False
            if tr["hot"] >= 3 and not tr["opened"]:
                tr["opened"], tr["uid"] = True, self._new_uid()
                self._ev("open", st, "van_loaded_without_precooling", "critical", tr["start"], ts,
                         (st.n - tr["idx"] + 1) * 5, tr["peak"],
                         "Vehicle %s loaded without pre-cooling (started above 8 C)" % st.asset_id, tr["uid"])
            window_done = off >= 5
            if window_done and tr["hot"] < 3:
                continue                       # not an incident
            if window_done and not tr["scan"]:
                self._close_trip(st, tr)
                continue
            keep.append(tr)
        st.trips = keep

    def _close_trip(self, st, tr):
        dur = tr["scan_n"] * 5
        self._ev("close", st, "van_loaded_without_precooling", "critical", tr["start"], tr["last"], dur,
                 tr["peak"], "Vehicle %s loaded without pre-cooling (>8 C for %d min)" % (st.asset_id, dur),
                 tr["uid"] or self._new_uid())

    # ---- rule 4
    def _rule4(self, st, ts, temp, valid):
        # run above 9.5 C (critical, 60 min)
        if valid and temp > 9.5:
            if st.crit is None:
                st.crit = _Run(ts, temp)
            c = st.crit
            c.add(ts, temp)
            if c.n >= 12 and not c.opened:
                c.opened, c.uid = True, self._new_uid()
                if st.warn is not None:
                    st.warn.crit_seen = True
                    if st.warn.opened:           # more severe: replace the 8.5 C alert
                        self._ev("superseded", st, "cabinet_failure", "critical", st.warn.start, ts,
                                 st.warn.n * 5, st.warn.peak, "replaced by the 9.5 C / 60 min alert",
                                 st.warn.uid)
                self._ev("open", st, "cabinet_failure", "critical", c.start, ts, 60, c.peak,
                         "Cabinet %s cooling failure: > 9.5 C for 60 min (peak %.2f C)" % (st.asset_id, c.peak),
                         c.uid)
        elif st.crit is not None:
            c = st.crit
            st.crit = None
            if c.n >= 12:
                dur = c.n * 5
                self._ev("close", st, "cabinet_failure", "critical", c.start, c.last, dur, c.peak,
                         "Display cabinet failure: sustained >9.5 C for %d min (peak %.2f C)" % (dur, c.peak),
                         c.uid)
        # run above 8.5 C (critical, 120 min), only if no >9.5 C failure lies inside it
        if valid and temp > 8.5:
            if st.warn is None:
                st.warn = _Run(ts, temp)
                st.warn.crit_seen = False
            w = st.warn
            w.add(ts, temp)
            if w.n >= 24 and not w.opened and not w.crit_seen:
                w.opened, w.uid = True, self._new_uid()
                self._ev("open", st, "cabinet_failure", "critical", w.start, ts, 120, w.peak,
                         "Cabinet %s cooling failure: > 8.5 C for 120 min (peak %.2f C)" % (st.asset_id, w.peak),
                         w.uid)
        elif st.warn is not None:
            self._close_warn(st)

    def _close_warn(self, st):
        w = st.warn
        st.warn = None
        if w is not None and w.n >= 24 and not w.crit_seen:
            dur = w.n * 5
            note = " (note: TS-U07 sensor drift)" if st.sid == "TS-U07" else ""
            self._ev("close", st, "cabinet_failure", "critical", w.start, w.last, dur, w.peak,
                     "Display cabinet failure: sustained >8.5 C for %d min (peak %.2f C)%s" % (dur, w.peak, note),
                     w.uid or self._new_uid())

    # ---- rule 5a
    def _rule5a(self, st, ts, temp, valid, onb_b):
        if onb_b:
            st.run_onb += 1
            mid = st.run_onb > 6
        else:
            st.run_onb, mid = 0, False
        if valid and mid and temp > 10.0:
            if st.r5a is None:
                st.r5a = _Run(ts, temp)
            r = st.r5a
            r.add(ts, temp)
            if r.n >= 6 and not r.opened:
                r.opened, r.uid = True, self._new_uid()
                self._ev("open", st, "refrigeration_failure", "critical", r.start, ts, 30, r.peak,
                         "Vehicle %s reefer failure in transit: >10.0 C for 30 min (peak %.2f C)" % (
                             st.asset_id, r.peak), r.uid)
        elif st.r5a is not None:
            self._close_5a(st)

    def _close_5a(self, st):
        r = st.r5a
        st.r5a = None
        if r is not None and r.n >= 6:
            dur = r.n * 5
            self._ev("close", st, "refrigeration_failure", "critical", r.start, r.last, dur, r.peak,
                     "Vehicle %s reefer failure in transit: >10.0 C for %d min (peak %.2f C)" % (
                         st.asset_id, dur, r.peak), r.uid or self._new_uid())

    # ---- rule 5b (cold room, both sensors)
    def _rule5b(self, st, ts, temp):
        slot = self.cr_buf.setdefault(ts, {})
        slot[st.sid] = temp
        if "TS-CR-1" in slot and "TS-CR-2" in slot:
            del self.cr_buf[ts]
            for old in [k for k in self.cr_buf if k < ts]:   # incomplete older slots count as not hot
                del self.cr_buf[old]
            if self.cr_last_ts is not None and ts < self.cr_last_ts:
                self._cr_finish()
            self.cr_last_ts = ts
            t1, t2 = slot["TS-CR-1"], slot["TS-CR-2"]
            if (not _isnan(t1)) and (not _isnan(t2)) and t1 > 7.0 and t2 > 7.0:
                pk = max(t1, t2)
                if self.cr_run is None:
                    self.cr_run = _Run(ts, pk)
                r = self.cr_run
                r.add(ts, pk)
                if r.n >= 6 and not r.opened:
                    r.opened, r.uid = True, self._new_uid()
                    self._ev("open", None, "refrigeration_failure", "critical", r.start, ts, 30, r.peak,
                             "Depot cold room: both sensors > 7.0 C for 30 min (peak %.2f C)" % r.peak, r.uid,
                             asset_id="DEPOT_COLDROOM", sensor_id="TS-CR-1+TS-CR-2", placement="cold_room")
            elif self.cr_run is not None:
                self._cr_finish()

    def _cr_finish(self):
        r = self.cr_run
        self.cr_run = None
        if r is not None and r.n >= 6:
            dur = r.n * 5
            self._ev("close", None, "refrigeration_failure", "critical", r.start, r.last, dur, r.peak,
                     "Depot cold room refrigeration failure: both sensors >7.0 C for %d min (peak %.2f C)" % (
                         dur, r.peak), r.uid or self._new_uid(),
                     asset_id="DEPOT_COLDROOM", sensor_id="TS-CR-1+TS-CR-2", placement="cold_room")

    # ---- end of data / loop restart for one sensor
    def finish_sensor(self, st):
        self._close_r1(st)
        self._close_r2(st)
        for tr in st.trips:
            if tr["hot"] >= 3:
                self._close_trip(st, tr)
        st.trips = []
        if st.crit is not None:
            c = st.crit
            st.crit = None
            if c.n >= 12:
                dur = c.n * 5
                self._ev("close", st, "cabinet_failure", "critical", c.start, c.last, dur, c.peak,
                         "Display cabinet failure: sustained >9.5 C for %d min (peak %.2f C)" % (dur, c.peak),
                         c.uid)
        self._close_warn(st)
        self._close_5a(st)
        if st.asset_id == "DEPOT_COLDROOM":
            self._cr_finish()


# ---------------------------------------------------------------------------
# LIVE MQTT STREAM DETECTOR
# ---------------------------------------------------------------------------
class LiveIncidentMonitor:
    """Subscribes to telemetry (through process_message) and publishes alert events."""

    def __init__(self, client=None, quiet=False):
        self.client = client
        self.quiet = quiet
        self.alert_counter = 0
        self.alert_ids = {}                   # uid -> alert_id
        self.messages = 0
        self.engine = StreamEngine(self._on_event)

    def _on_event(self, ev):
        uid = ev["uid"]
        if uid not in self.alert_ids:
            self.alert_counter += 1
            self.alert_ids[uid] = self.alert_counter
        idx = self.alert_ids[uid]
        payload = make_alert_payload(idx, ev["type"], ev["severity"], ev["asset_id"], ev["sensor_id"],
                                     ev["placement"], ev["start"], ev["end"], ev["duration_min"],
                                     ev["peak_temp_c"], ev["message"])
        status = {"open": "open", "close": "closed", "superseded": "superseded"}[ev["event"]]
        payload["status"] = status
        topic = ALERT_TOPIC_FMT % ev["asset_id"]
        if self.client is not None:
            self.client.publish(topic, json.dumps(payload, separators=(",", ":")), qos=1, retain=False)
        if not self.quiet:
            print("[ALERT %-10s -> %s] %s | %s (%s) | %s -> %s | %d min | peak=%s C | %s" % (
                status.upper(), topic, ev["type"].upper(), ev["asset_id"], ev["sensor_id"],
                ev["start"], ev["end"], ev["duration_min"], ev["peak_temp_c"], ev["message"]))

    def process_message(self, m):
        self.messages += 1
        self.engine.process(m)


def run_live(args):
    client = make_client("coldchain-incident-detector")
    monitor = LiveIncidentMonitor(client)
    client.reconnect_delay_set(min_delay=1, max_delay=30)   # reconnect automatically after a broker restart

    def on_connect(c, userdata, *cb_args):
        c.subscribe("coldchain/+/+/telemetry", qos=1)        # also re-subscribes after a reconnect
        print("Connected to MQTT broker at %s:%d. Listening on coldchain/+/+/telemetry ..." % (
            args.host, args.port))
        print("Publishing alerts to coldchain/alerts/<asset_id> (Ctrl+C to stop)\n")

    def on_disconnect(c, userdata, *cb_args):
        print("Connection to the broker lost; trying to reconnect ...")

    def on_message(c, userdata, msg):
        try:
            monitor.process_message(json.loads(msg.payload))
            if monitor.messages % 7200 == 0:
                print("  [detector] %d readings processed, %d alerts sent" % (
                    monitor.messages, monitor.alert_counter))
        except Exception as e:
            print("Error processing message on %s: %s" % (msg.topic, e))

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    client.connect(args.host, args.port, keepalive=60)
    try:
        client.loop_forever(retry_first_connection=True)
    except KeyboardInterrupt:
        print("\nIncident detector stopped. %d readings processed, %d alerts published." % (
            monitor.messages, monitor.alert_counter))
    finally:
        client.disconnect()


PRIORITY = ["refrigeration_failure", "cabinet_failure", "van_loaded_without_precooling",
            "door_left_open", "temp_above_8c"]          # which rule names a merged event
OUT_EVENTS_CSV = os.path.join("output_clean", "incident_events.csv")


def consolidate(inc_df):
    """Merge incidents of the same asset that overlap or touch (several rules often fire for the same
    physical event, e.g. temp_above_8c + cabinet_failure) into one event. Returns a DataFrame."""
    if inc_df.empty:
        return pd.DataFrame()
    d = inc_df.copy()
    d["s"] = pd.to_datetime(d["start"].str[:19])
    d["e"] = pd.to_datetime(d["end"].str[:19])
    rows = []
    for asset, g in d.sort_values(["asset_id", "s"]).groupby("asset_id", sort=True):
        cur = None
        for r in g.itertuples(index=False):
            if cur is not None and r.s <= cur["e"] + pd.Timedelta(minutes=5):
                cur["e"] = max(cur["e"], r.e)
                cur["peak"] = max(cur["peak"], r.peak_temp_c)
                cur["types"].add(r.type)
                cur["sensors"].add(r.sensor_id)
                cur["n"] += 1
            else:
                if cur is not None:
                    rows.append(cur)
                cur = {"asset_id": asset, "s": r.s, "e": r.e, "peak": r.peak_temp_c,
                       "types": {r.type}, "sensors": {r.sensor_id}, "n": 1}
        rows.append(cur)
    out = pd.DataFrame([{
        "asset_id": c["asset_id"],
        "sensor_id": "+".join(sorted(c["sensors"])),
        "primary_type": min(c["types"], key=PRIORITY.index),
        "all_types": "+".join(sorted(c["types"], key=PRIORITY.index)),
        "start": c["s"].strftime("%Y-%m-%dT%H:%M:%S") + mf.TZ_SUFFIX,
        "end": c["e"].strftime("%Y-%m-%dT%H:%M:%S") + mf.TZ_SUFFIX,
        "duration_min": int((c["e"] - c["s"]).total_seconds() / 60) + 5,
        "peak_temp_c": round(float(c["peak"]), 2),
        "rules_fired": c["n"],
        "severity": "warning" if set(c["types"]) <= {"temp_above_8c", "door_left_open"} and c["peak"] <= 10
                    else "critical",
    } for c in rows])
    out = out.sort_values(["start", "asset_id"]).reset_index(drop=True)
    out.insert(0, "event_id", ["EV-%05d" % (i + 1) for i in range(len(out))])
    return out


def run_batch(args):
    print("Reading cleaned sensor data from %s ..." % args.file)
    df = mf.read_clean(args.file)
    inc_df = detect_all_batch(df)

    os.makedirs(os.path.dirname(OUT_INCIDENTS_CSV), exist_ok=True)
    inc_df.to_csv(OUT_INCIDENTS_CSV, index=False)
    ev_df = consolidate(inc_df)
    if not ev_df.empty:
        ev_df.to_csv(OUT_EVENTS_CSV, index=False)

    print("\n=== INCIDENT DETECTION SUMMARY ===")
    print("Total incidents detected: %d\n" % len(inc_df))
    if not inc_df.empty:
        print("Counts by incident type:")
        print(inc_df["type"].value_counts().to_string())
        print("\nConsolidated events (overlapping rules of one asset merged): %d" % len(ev_df))
        print(ev_df["primary_type"].value_counts().to_string())
        print("\nCounts by asset_id:")
        print(inc_df["asset_id"].value_counts().to_string())
        print("\nFirst 25 detected incidents:")
        cols = ["asset_id", "sensor_id", "type", "start", "end", "duration_min", "peak_temp_c"]
        print(inc_df[cols].head(25).to_string(index=False))

    with open(OUT_SUMMARY_MD, "w", encoding="utf-8") as f:
        f.write("# Detected Cold-Chain Incidents (1 Apr - 30 Sep 2025)\n\n")
        f.write("Total incidents detected: **%d**\n\n" % len(inc_df))
        if not inc_df.empty:
            f.write("## Summary by Incident Type\n\n")
            f.write("| Incident Type | Count |\n|---|---|\n")
            for k, v in inc_df["type"].value_counts().items():
                f.write("| `%s` | %d |\n" % (k, v))
            f.write("\n## Consolidated events (overlapping rules of one asset merged): %d\n\n" % len(ev_df))
            f.write("| Primary type | Events |\n|---|---|\n")
            for k, v in ev_df["primary_type"].value_counts().items():
                f.write("| `%s` | %d |\n" % (k, v))
            f.write("\n## Full Incident List (`asset_id`, `start`, `end`, `type`)\n\n")
            f.write("| Asset | Sensor | Type | Start | End | Duration (min) | Peak (C) |\n")
            f.write("|---|---|---|---|---|---|---|\n")
            for r in inc_df.itertuples(index=False):
                f.write("| %s | %s | `%s` | %s | %s | %d | %.2f |\n" % (
                    r.asset_id, r.sensor_id, r.type, r.start, r.end, r.duration_min, r.peak_temp_c))
    print("\nSaved full CSV list to: %s" % OUT_INCIDENTS_CSV)
    print("Saved consolidated event list to: %s" % OUT_EVENTS_CSV)
    print("Saved Markdown table to: %s" % OUT_SUMMARY_MD)

    if args.publish_batch and not inc_df.empty:
        print("\nPublishing %d batch alerts to MQTT (%s:%d) ..." % (len(inc_df), args.host, args.port))
        client = make_client("coldchain-batch-alerter")
        client.connect(args.host, args.port, keepalive=60)
        client.loop_start()
        info = None
        for idx, r in enumerate(inc_df.itertuples(index=False), start=1):
            payload = make_alert_payload(
                idx, r.type, r.severity, r.asset_id, r.sensor_id, r.placement,
                r.start, r.end, r.duration_min, r.peak_temp_c, r.details)
            payload["status"] = "closed"
            info = client.publish(ALERT_TOPIC_FMT % r.asset_id, json.dumps(payload, separators=(",", ":")), qos=1)
            if idx % 200 == 0:
                info.wait_for_publish()
        info.wait_for_publish()
        client.loop_stop()
        client.disconnect()
        print("Published all %d alerts." % len(inc_df))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=mf.CLEAN_FILE, help="cleaned dataset path")
    ap.add_argument("--host", default="localhost", help="MQTT broker host")
    ap.add_argument("--port", type=int, default=1883, help="MQTT broker port")
    ap.add_argument("--live", action="store_true", help="subscribe to live MQTT telemetry and publish alerts")
    ap.add_argument("--batch", action="store_true", help="scan cleaned CSV and generate incident list")
    ap.add_argument("--publish-batch", action="store_true", help="publish batch-detected alerts to MQTT")
    args = ap.parse_args()

    if args.live:
        run_live(args)
    else:
        run_batch(args)


if __name__ == "__main__":
    main()
