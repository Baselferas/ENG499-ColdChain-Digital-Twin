"""
Final list of detected SENSOR FAULTS (as opposed to cold chain incidents).

Reads the cleaned file and reports, per sensor:
  * offline  : gap of 24 h or more (logger offline)                       -> fault
  * coverage : gaps of 30 min .. 24 h (e.g. mobile coverage on a route)   -> data quality note
  * drift / step : slow drift or calibration step of a fixed sensor against its peer group
                   (same method as the Week 2 cleaning: daily median minus peer median,
                   step and flat-then-ramp fit, flagged if size >= 0.6 C and explained >= 0.5)
  * spikes   : readings removed as spikes (count only)

Run:    python sensor_fault_report.py   (from the iot/ folder, after sensor_cleaning.py)
Output: output_clean/sensor_faults.csv   (one row per fault or note)
        output_clean/sensor_faults.md    (table for the report)
"""
import argparse
import os

import numpy as np
import pandas as pd

import message_format as mf
import sensor_cleaning as sc

OUT_CSV = os.path.join("output_clean", "sensor_faults.csv")
OUT_MD = os.path.join("output_clean", "sensor_faults.md")
OFFLINE_MIN = sc.OUTAGE_MIN          # 24 h
COVERAGE_MIN = 30                    # gaps of this length or more are listed


def gap_runs(g):
    """Runs of quality == 'gap' for one sensor: list of (start, end, minutes)."""
    is_gap = (g["quality"] == "gap").to_numpy()
    t = g["dtime"].to_numpy()
    out, i, n = [], 0, len(g)
    while i < n:
        if is_gap[i]:
            j = i
            while j + 1 < n and is_gap[j + 1]:
                j += 1
            out.append((pd.Timestamp(t[i]), pd.Timestamp(t[j]), (j - i + 1) * 5))
            i = j + 1
        else:
            i += 1
    return out


def iso(ts):
    return ts.strftime("%Y-%m-%dT%H:%M:%S") + mf.TZ_SUFFIX


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=mf.CLEAN_FILE)
    args = ap.parse_args()

    df = mf.read_clean(args.file)
    df["dtime"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["sensor_id", "dtime"])
    rows = []

    # ---- offline periods and coverage gaps
    for sid, g in df.groupby("sensor_id", sort=True):
        asset, placement = g["asset_id"].iloc[0], g["placement"].iloc[0]
        for s, e, mins in gap_runs(g):
            if mins >= OFFLINE_MIN:
                rows.append({"sensor_id": sid, "asset_id": asset, "fault": "offline", "start": iso(s),
                             "end": iso(e), "size": "%.0f h" % (mins / 60.0),
                             "evidence": "no readings for %d min (%.1f h); values left empty (quality=gap)" % (
                                 mins, mins / 60.0),
                             "handling": "dashboard shows 'unknown'; not filled"})
            elif mins >= COVERAGE_MIN:
                rows.append({"sensor_id": sid, "asset_id": asset, "fault": "coverage_gap", "start": iso(s),
                             "end": iso(e), "size": "%d min" % mins,
                             "evidence": "gap of %d min; values left empty (quality=gap)" % mins,
                             "handling": "dashboard shows 'unknown'; not filled"})

    # ---- drift / step of the fixed sensors against their peers
    fixed = df[df["placement"].isin(["display_cabinet", "cold_room_front", "cold_room_back"])]
    wide = fixed.pivot_table(index="dtime", columns="sensor_id", values="temperature_c")
    cnt = fixed.assign(v=fixed["temperature_c"].notna()).pivot_table(
        index="dtime", columns="sensor_id", values="v", aggfunc="sum")
    daily = wide.resample("D").median()
    ok = wide.notna().resample("D").sum() >= 12
    daily = daily.where(ok)
    group = {s: ("cold_room" if s.startswith("TS-CR") else "cabinet") for s in daily.columns}
    resid = pd.DataFrame(index=daily.index)
    for sid in daily.columns:
        peers = [s for s in daily.columns if group[s] == group[sid]]
        resid[sid] = daily[sid] - daily[peers].median(axis=1)
    for sid in resid.columns:
        ch = sc.find_change(resid[sid])
        if sc.significant(ch):
            asset = df.loc[df["sensor_id"] == sid, "asset_id"].iloc[0]
            kind = ch["type"]
            rows.append({"sensor_id": sid, "asset_id": asset, "fault": kind,
                         "start": iso(ch["start"]), "end": iso(daily.index[-1]),
                         "size": "%+.2f C" % ch["size_c"],
                         "evidence": "%s vs peer median, explains %.0f %% of the daily residual%s" % (
                             "ramp %.2f C/month" % (ch["slope_per_day"] * 30) if kind == "drift"
                             else "step", 100 * ch["explained"],
                             "" if kind == "step" else ", reaches %+.2f C by %s" % (
                                 ch["size_c"], daily.index[-1].strftime("%d %b"))),
                         "handling": "reported, not corrected; readings after the start date read too %s" % (
                             "warm" if ch["size_c"] > 0 else "cold")})

    # ---- spikes (count only)
    sp = df[df["quality"] == "spike_removed"].groupby("sensor_id").size()
    for sid, n in sp.items():
        asset = df.loc[df["sensor_id"] == sid, "asset_id"].iloc[0]
        rows.append({"sensor_id": sid, "asset_id": asset, "fault": "spikes_removed", "start": "", "end": "",
                     "size": "%d readings" % n, "evidence": "isolated readings far from the rolling median",
                     "handling": "replaced by interpolation (quality=spike_removed)"})

    out = pd.DataFrame(rows)
    order = {"offline": 0, "drift": 1, "step": 2, "coverage_gap": 3, "spikes_removed": 4}
    out["o"] = out["fault"].map(order)
    out = out.sort_values(["o", "sensor_id", "start"]).drop(columns="o").reset_index(drop=True)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    major = out[out["fault"].isin(["offline", "drift", "step"])]
    cov = out[out["fault"] == "coverage_gap"]
    spk = out[out["fault"] == "spikes_removed"]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# Detected sensor faults\n\n| Sensor | Fault | Start | End | Size | Evidence |\n|---|---|---|---|---|---|\n")
        for r in major.itertuples(index=False):
            f.write("| %s | %s | %s | %s | %s | %s |\n" % (r.sensor_id, r.fault, r.start, r.end, r.size, r.evidence))
        f.write("\nCoverage gaps (30 min - 24 h): %d on %d sensors. Spikes removed: %d readings on %d sensors.\n" % (
            len(cov), cov["sensor_id"].nunique(), int(spk["size"].str.extract(r"(\d+)")[0].astype(int).sum()),
            len(spk)))
    print("Sensor faults (offline / drift / step):")
    print(major[["sensor_id", "fault", "start", "end", "size", "evidence"]].to_string(index=False)
          if not major.empty else "  none")
    print("\nCoverage gaps >= %d min: %d (sensors: %s)" % (
        COVERAGE_MIN, len(cov), ", ".join(sorted(cov["sensor_id"].unique())) or "-"))
    print("Spikes removed: %d readings on %d sensors" % (
        int(spk["size"].str.extract(r"(\d+)")[0].astype(int).sum()) if len(spk) else 0, len(spk)))
    print("\nSaved: %s and %s" % (OUT_CSV, OUT_MD))


if __name__ == "__main__":
    main()
