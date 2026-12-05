"""
Distribution plans (interface IE-2 -> CSE-3).

IE-2's native export (optimizer/plans/plan_<instance>.json) is read directly:
  {instance_id, date, selected_method, status, objective_value, solve_time_sec, vehicles_used,
   routes:[{vehicle_id, route, stops:[{node, arrival_time, arrival_minutes}]}],
   allocations:[{store_id, vehicle_id, lot_id, crates, rsl_pred}], benchmark_comparison:{...}}

The twin adds checks to every row:
  rsl_check_days   IE-2's rsl_at_delivery_days if given, else label_expiry_date - planned_arrival (from lots.csv)
  below_min_rsl    rsl_check_days < 2 days (stores reject the crates)
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import config as cfg
from .data_store import to_naive

log = logging.getLogger("twin.plans")

ALIAS = {
    "route_id": ["route_id", "route"],
    "store_id": ["store_id", "store", "destination"],
    "lot_id": ["lot_id", "lot"],
    "vehicle_id": ["vehicle_id", "vehicle", "van"],
    "stop_seq": ["stop_seq", "seq", "stop", "stop_no", "order"],
    "crates": ["crates", "qty", "quantity"],
    "planned_arrival": ["planned_arrival", "arrival", "eta"],
    "rsl_at_delivery_days": ["rsl_at_delivery_days", "rsl_delivery", "predicted_rsl_days"],
    "plan_date": ["plan_date", "date", "day"],
    "method": ["method", "approach"],
}
REQUIRED = ["route_id", "store_id", "lot_id"]
TIME_COLS = ["planned_arrival"]


def _files() -> dict:
    if not cfg.PLANS_DIR.exists():
        return {}
    return {p.stem: p for p in sorted(cfg.PLANS_DIR.iterdir()) if p.suffix.lower() in (".csv", ".json")}


def _flatten_ie2(data: dict) -> pd.DataFrame:
    """IE-2's nested plan (routes + allocations) -> flat rows (one per stop and lot)."""
    day = pd.Timestamp(data["date"]) if data.get("date") else pd.NaT
    stops = []
    for r in data.get("routes") or []:
        for seq, st in enumerate(r.get("stops") or [], 1):
            arr = day + pd.Timedelta(minutes=float(st.get("arrival_minutes") or 0)) if pd.notna(day) else pd.NaT
            stops.append({
                "route_id": r.get("vehicle_id"),
                "vehicle_id": r.get("vehicle_id"),
                "stop_seq": seq,
                "store_id": st.get("node"),
                "planned_arrival": arr,
            })
    stops = pd.DataFrame(stops, columns=["route_id", "vehicle_id", "stop_seq", "store_id", "planned_arrival"])
    alloc = pd.DataFrame(data.get("allocations") or [], columns=["store_id", "vehicle_id", "lot_id", "crates", "rsl_pred"])
    alloc = alloc.rename(columns={"rsl_pred": "rsl_at_delivery_days", "vehicle_id": "alloc_vehicle"})
    out = stops.merge(alloc, on="store_id", how="outer")
    out["vehicle_id"] = out["vehicle_id"].fillna(out["alloc_vehicle"])
    out["route_id"] = out["route_id"].fillna(out["vehicle_id"]).fillna("UNROUTED")
    out["lot_id"] = out["lot_id"].fillna("n/a")
    out["plan_date"] = data.get("date")
    out["method"] = data.get("selected_method")
    return out.drop(columns=["alloc_vehicle"])


def _read(path) -> tuple[dict, pd.DataFrame]:
    meta: dict = {}
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict) and "routes" in data and "allocations" in data:
            meta = {k: data.get(k) for k in ("instance_id", "date", "status", "objective_value",
                                             "solve_time_sec", "vehicles_used", "benchmark_comparison")}
            meta["method"] = data.get("selected_method")
            return meta, _flatten_ie2(data)
        if isinstance(data, dict):
            meta = {k: v for k, v in data.items() if k != "rows"}
            data = data.get("rows", data.get("stops", []))
        df = pd.DataFrame(data)
    else:
        df = pd.read_csv(path)
    low = {c: str(c).strip().lower() for c in df.columns}
    df = df.rename(columns=low)
    ren = {}
    for canon, names in ALIAS.items():
        for n in names:
            if n in df.columns and canon not in df.columns:
                ren[n] = canon
                break
    return meta, df.rename(columns=ren)


def list_plans() -> list[dict]:
    out = []
    for pid, p in _files().items():
        try:
            meta, df = _read(p)
            out.append({
                "plan_id": pid,
                "file": p.name,
                "rows": int(len(df)),
                "routes": int(df["route_id"].nunique()) if "route_id" in df else None,
                "method": meta.get("method") or (df["method"].iloc[0] if "method" in df and len(df) else None),
            })
        except Exception as exc:  # noqa: BLE001
            out.append({"plan_id": pid, "file": p.name, "error": str(exc)})
    return out


def _records(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df.to_dict("records"):
        rec = {}
        for k, v in r.items():
            if isinstance(v, pd.Timestamp):
                rec[k] = None if pd.isna(v) else v.isoformat()
            elif isinstance(v, (np.integer,)):
                rec[k] = int(v)
            elif isinstance(v, (np.floating, float)):
                rec[k] = None if pd.isna(v) else float(v)
            elif isinstance(v, (np.bool_,)):
                rec[k] = bool(v)
            else:
                rec[k] = None if v is pd.NaT or (not isinstance(v, (list, dict)) and pd.isna(v)) else v
        out.append(rec)
    return out


def load_plan(plan_id: str, store) -> dict:
    files = _files()
    if plan_id not in files:
        raise KeyError(plan_id)
    meta, df = _read(files[plan_id])
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Plan '{plan_id}' misses required columns: {missing} (see backend/plans.py for the schema)")

    for c in TIME_COLS:
        df[c] = to_naive(df[c]) if c in df.columns else pd.NaT
    for c in ("crates", "rsl_at_delivery_days"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    for c in ("vehicle_id", "method", "plan_date"):
        if c not in df.columns:
            df[c] = None
    df["route_id"], df["store_id"], df["lot_id"] = (df[c].astype(str) for c in REQUIRED)
    if "stop_seq" not in df.columns:
        order = df.sort_values(["route_id", "planned_arrival"], kind="stable")
        df["stop_seq"] = order.groupby("route_id").cumcount() + 1
    df["stop_seq"] = pd.to_numeric(df["stop_seq"], errors="coerce")
    df = df.sort_values(["route_id", "stop_seq"]).reset_index(drop=True)

    exp = pd.to_datetime(store.lots.set_index("lot_id")["label_expiry_date"], errors="coerce")
    exp = exp[~exp.index.duplicated(keep="first")]
    ref = df["planned_arrival"].fillna(pd.to_datetime(df["plan_date"], errors="coerce"))
    df["label_days_at_delivery"] = ((df["lot_id"].map(exp) - ref).dt.total_seconds() / 86400).round(2)
    df["rsl_check_days"] = df["rsl_at_delivery_days"].fillna(df["label_days_at_delivery"])
    df["rsl_source"] = np.where(df["rsl_at_delivery_days"].notna(), "IE-2 plan (lot RSL)", "label (lots.csv)")
    df["below_min_rsl"] = (df["rsl_check_days"] < cfg.MIN_RSL_DELIVERY).fillna(False)
    df["lot_known"] = df["lot_id"].isin(exp.index)

    routes = []
    for rid, g in df.groupby("route_id", sort=True):
        routes.append({
            "route_id": rid,
            "vehicle_id": g["vehicle_id"].dropna().iloc[0] if g["vehicle_id"].notna().any() else None,
            "stops": int(len(g)),
            "stores": " → ".join(g["store_id"].drop_duplicates()),
            "crates": None if g["crates"].isna().all() else float(g["crates"].sum()),
            "last_arrival": None if g["planned_arrival"].isna().all() else g["planned_arrival"].max().isoformat(),
            "below_min_rsl": int(g["below_min_rsl"].sum()),
        })
    summ = {
        "routes": len(routes),
        "stops": int(len(df)),
        "stores": int(df["store_id"].nunique()),
        "lots": int(df["lot_id"].nunique()),
        "crates": None if df["crates"].isna().all() else float(df["crates"].sum()),
        "below_min_rsl": int(df["below_min_rsl"].sum()),
        "unknown_lots": int((~df["lot_known"]).sum()),
    }
    mth = meta.get("method") or (df["method"].dropna().iloc[0] if df["method"].notna().any() else None)
    return {
        "plan_id": plan_id,
        "method": mth,
        "meta": {k: v for k, v in meta.items() if isinstance(v, (str, int, float))},
        "benchmark": meta.get("benchmark_comparison"),
        "summary": summ,
        "routes": routes,
        "rows": _records(df),
    }
