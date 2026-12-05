"""
Creates an EXAMPLE IE-2 plan from real lots/stores of the data (placeholder until IE-2 delivers the real files):
    python -m backend.make_sample_plan [--date 2025-06-05]
Writes <COLDCHAIN_DATA>/plans/sample_plan.csv (the agreed schema; IE-2 may also deliver JSON).
Delete these files when IE-2's plans arrive.
"""
from __future__ import annotations

import argparse

import pandas as pd

from . import config as cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2025-06-05")
    ap.add_argument("--stores", type=int, default=6)
    a = ap.parse_args()
    su = pd.read_csv(cfg.DATA_DIR / "traceability" / "shipment_units.csv", parse_dates=["delivery_date"])
    day = su[su["delivery_date"] == pd.Timestamp(a.date)]
    if day.empty:
        day = su[su["delivery_date"] >= cfg.WARMUP_END]
        day = day[day["delivery_date"] == day["delivery_date"].min()]
    day = day.sort_values(["route", "su_id"]).head(a.stores)
    d0 = pd.Timestamp(day["delivery_date"].iloc[0]).normalize()
    rows = []
    for route, g in day.groupby("route"):
        t = d0 + pd.Timedelta(hours=6)
        for seq, (_, r) in enumerate(g.iterrows(), 1):
            arr = t + pd.Timedelta(minutes=35 * seq)
            rows.append({
                "plan_date": d0.date().isoformat(), "route_id": route, "vehicle_id": r["vehicle_id"], "stop_seq": seq,
                "store_id": r["store"], "lot_id": r["lot_id"], "crates": r["crates"],
                "depart_time": t.isoformat(), "planned_arrival": arr.isoformat(),
                "window_start": (arr - pd.Timedelta(minutes=30)).isoformat(),
                "window_end": (arr + pd.Timedelta(minutes=60)).isoformat(),
                "rsl_at_delivery_days": "", "leg_km": round(8 + 3.5 * seq, 1), "method": "SAMPLE (RSL-based)"})
    out = cfg.PLANS_DIR
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sample_plan.csv", index=False)
    print(f"{len(df)} stops written to {out}")


if __name__ == "__main__":
    main()
