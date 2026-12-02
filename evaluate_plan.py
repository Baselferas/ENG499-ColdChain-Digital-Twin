#!/usr/bin/env python3
"""
ENG499 Multidisciplinary Project - Cold Chain Digital Twin
Role: IE-3 (Evaluation & Project Coordination Lead)
File: evaluate_plan.py (Stage 1 / Stage 2 Final Evaluation Version)

Description:
    Scores any distribution plan (FIFO Baseline or IE-2 RSL+VRPTW JSON from
    `plans/plan_<instance>.json`) against ground-truth `rsl_true_days` across
    all required Stage 2 KPIs:
      1. Store Waste (spoiled crates at retail, waste rate %, waste cost at 480 TRY/crate)
      2. Depot Waste (unallocated/expired depot crates with rsl_true_days <= 0 or < min_rsl_days)
      3. Crates Delivered Below Minimum RSL (rsl_true_days < 2.0 days)
      4. Crates Sold Above Quality Limit (delivered crates that remain within safe quality
         through the retail shelf cycle, i.e., delivered_crates - store_waste_crates)
      5. Total Routing Distance (km) & Transport Cost (1,500 TRY/vehicle + 14 TRY/km)
      6. Time-Window Lateness (late stops, late minutes, penalty at 5 TRY/min)
      7. Total System Cost (Transport + Store Waste + Depot Waste + Lateness Penalty)

Usage:
    # Auto-scan all *_small.json files (default):
    python evaluate_plan.py

    # Scan all instance tiers (small, medium, full):
    python evaluate_plan.py --tier all

    # Run built-in 6-store demo to verify all Stage 2 metrics:
    python evaluate_plan.py --demo
"""

import argparse
import csv
import glob
import json
import os
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Project Cost & Service Parameters (Aligned with IE-1 & IE-2)
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    "min_rsl_days": 2.0,             # Minimum acceptable RSL at delivery (days)
    "expected_shelf_days": 2.0,      # Expected retail dwell time before sale (days)
    "fixed_vehicle_cost": 1500.0,    # TRY per dispatched vehicle-day
    "cost_per_km": 14.0,             # TRY per kilometer
    "waste_cost_per_crate": 480.0,   # TRY per spoiled crate (store or depot)
    "lateness_penalty_per_min": 5.0, # TRY per late minute
}

CABINET_DEGRADATION_MULT = {
    "good": 1.00,     # ~4 C display cabinet -> needs 2.00d RSL
    "average": 1.37,  # ~6 C display cabinet -> needs 2.74d RSL
    "poor": 1.79,     # ~8 C display cabinet -> needs 3.58d RSL
}


# ---------------------------------------------------------------------------
# Time & Utility Helpers
# ---------------------------------------------------------------------------
def hhmm_to_minutes(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    if ":" in text:
        parts = text.split(":")
        return int(parts[0]) * 60.0 + int(parts[1]) + (int(parts[2]) / 60.0 if len(parts) > 2 else 0.0)
    return float(text)


def minutes_to_hhmm(mins: float) -> str:
    total = int(round(mins))
    return f"{(total // 60) % 24:02d}:{total % 60:02d}"


# ---------------------------------------------------------------------------
# Baseline FIFO Plan Builder (Directly from instance JSON)
# ---------------------------------------------------------------------------
def build_fifo_baseline_plan(instance: Dict[str, Any]) -> Dict[str, Any]:
    """
    Constructs the traditional FIFO baseline plan from an optimizer instance:
      - Routing: Nearest-neighbour sequence using available vehicles.
      - Lot picking: Strict FIFO (oldest production_time first, ignoring RSL).
    """
    nodes = instance["nodes"]
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    stores = instance["stores"]
    lots = sorted(instance["depot_inventory"], key=lambda l: l.get("production_time", ""))
    vehicles = instance["vehicles"]
    dist_mat = instance["distance_km"]
    time_mat = instance["travel_time_min"]

    unvisited = list(stores)
    routes_out = []
    store_to_vehicle = {}

    for veh in vehicles:
        if not unvisited:
            break
        cap = veh["capacity_crates"]
        load = 0
        curr_idx = 0
        curr_time = hhmm_to_minutes(veh.get("earliest_departure", "05:30")) or 330.0
        stops = []

        while unvisited:
            candidates = [s for s in unvisited if load + s["order_crates"] <= cap]
            if not candidates:
                break
            next_store = min(
                candidates,
                key=lambda s: dist_mat[curr_idx][node_to_idx[s["store_id"]]],
            )
            nxt_idx = node_to_idx[next_store["store_id"]]
            arr_min = curr_time + time_mat[curr_idx][nxt_idx]
            tw_open = hhmm_to_minutes(next_store["tw_open"]) or 360.0
            service_start = max(arr_min, tw_open)
            service_dur = (
                next_store.get("service_min_fixed", 5.0)
                + next_store.get("service_min_per_crate", 0.5) * next_store["order_crates"]
            )
            curr_time = service_start + service_dur
            curr_idx = nxt_idx
            load += next_store["order_crates"]
            store_to_vehicle[next_store["store_id"]] = veh["vehicle_id"]
            stops.append({
                "node": next_store["store_id"],
                "arrival_time": minutes_to_hhmm(arr_min),
                "arrival_minutes": round(arr_min, 2),
            })
            unvisited.remove(next_store)

        if stops:
            routes_out.append({
                "vehicle_id": veh["vehicle_id"],
                "stops": stops,
            })

    rem_cap = {l["lot_id"]: l["crates"] for l in lots}
    allocations = []
    for store in stores:
        need = store["order_crates"]
        sid = store["store_id"]
        for lot in lots:
            if need <= 0:
                break
            lid = lot["lot_id"]
            take = min(need, rem_cap[lid])
            if take > 0:
                rem_cap[lid] -= take
                need -= take
                allocations.append({
                    "store_id": sid,
                    "vehicle_id": store_to_vehicle.get(sid),
                    "lot_id": lid,
                    "crates": take,
                })

    return {
        "instance_id": instance.get("instance_id", "unknown"),
        "date": instance.get("date", "N/A"),
        "selected_method": "FIFO_BASELINE",
        "routes": routes_out,
        "allocations": allocations,
    }


# ---------------------------------------------------------------------------
# Core KPI Evaluation Function (Stage 2 Full Metric Set)
# ---------------------------------------------------------------------------
def evaluate_plan_against_instance(
    plan: Dict[str, Any],
    instance: Dict[str, Any],
    params: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Scores any distribution plan against ground-truth `rsl_true_days` on all
    Stage 2 KPIs: store waste, depot waste, crates below min RSL, crates sold
    above quality limit, distance, lateness, and total system cost.
    """
    cfg = {**DEFAULT_PARAMS, **(params or {})}
    min_rsl = cfg["min_rsl_days"]
    shelf_days = cfg["expected_shelf_days"]
    fixed_cost = cfg["fixed_vehicle_cost"]
    cost_per_km = cfg["cost_per_km"]
    waste_unit_cost = cfg["waste_cost_per_crate"]
    late_penalty = cfg["lateness_penalty_per_min"]

    nodes = instance["nodes"]
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    dist_mat = instance["distance_km"]
    store_map = {s["store_id"]: s for s in instance["stores"]}
    lot_map = {l["lot_id"]: l for l in instance["depot_inventory"]}

    # 1. Routing, Distance & Time-Window Lateness
    active_vehicles = 0
    total_distance_km = 0.0
    total_stops = 0
    late_stops = 0
    total_lateness_min = 0.0

    for route in plan.get("routes", []):
        stops = route.get("stops", [])
        if not stops:
            continue
        active_vehicles += 1

        prev_idx = 0
        for stop in stops:
            sid = stop.get("node") or stop.get("store_id")
            curr_idx = node_to_idx[sid]
            total_distance_km += dist_mat[prev_idx][curr_idx]
            prev_idx = curr_idx
            total_stops += 1

            arr_min = stop.get("arrival_minutes")
            if arr_min is None:
                arr_min = hhmm_to_minutes(stop.get("arrival_time"))
            tw_close = hhmm_to_minutes(store_map[sid]["tw_close"])
            if arr_min is not None and tw_close is not None and arr_min > tw_close + 1e-6:
                late_stops += 1
                total_lateness_min += arr_min - tw_close

        total_distance_km += dist_mat[prev_idx][0]

    # 2. Store Waste, Min-RSL Breaches & Crates Sold Above Quality Limit
    total_crates = 0.0
    crates_below_min_rsl = 0.0
    store_waste_crates = 0.0
    allocated_by_lot: Dict[str, float] = {lid: 0.0 for lid in lot_map}

    for alloc in plan.get("allocations", []):
        crates = float(alloc.get("crates", 0))
        if crates <= 0:
            continue
        lid = alloc["lot_id"]
        sid = alloc.get("store_id")
        rsl_true = float(lot_map[lid]["rsl_true_days"])
        allocated_by_lot[lid] = allocated_by_lot.get(lid, 0.0) + crates
        total_crates += crates

        if rsl_true < min_rsl:
            crates_below_min_rsl += crates

        # Cabinet-adjusted required shelf life (defaults to "good" = 1.00x if not provided)
        cab_class = str(store_map.get(sid, {}).get("cabinet_class", "good")).lower()
        mult = CABINET_DEGRADATION_MULT.get(cab_class, 1.00)
        req_shelf_days = shelf_days * mult

        if rsl_true <= 0.0:
            store_waste_crates += crates
        elif rsl_true < req_shelf_days:
            store_waste_crates += crates * (1.0 - (rsl_true / req_shelf_days))

    # Crates sold above quality limit = delivered crates that do not spoil before sale
    crates_sold_above_quality_limit = max(0.0, total_crates - store_waste_crates)

    # 3. Depot Waste (Unallocated depot crates that are expired or below dispatchable min RSL)
    # Any remaining crate at the depot with rsl_true_days < min_rsl cannot be legally dispatched
    # on the following day (after 1 more day in cold room it falls further below min_rsl) and is
    # counted as depot waste.
    depot_waste_crates = 0.0
    for lid, lot in lot_map.items():
        initial_crates = float(lot.get("crates", 0))
        used_crates = allocated_by_lot.get(lid, 0.0)
        leftover_crates = max(0.0, initial_crates - used_crates)
        rsl_true = float(lot["rsl_true_days"])
        if leftover_crates > 0 and rsl_true < min_rsl:
            depot_waste_crates += leftover_crates

    # 4. Rates & Costs
    store_waste_rate_pct = (store_waste_crates / total_crates * 100.0) if total_crates > 0 else 0.0
    below_min_rsl_pct = (crates_below_min_rsl / total_crates * 100.0) if total_crates > 0 else 0.0
    sold_above_limit_pct = (crates_sold_above_quality_limit / total_crates * 100.0) if total_crates > 0 else 0.0
    late_rate_pct = (late_stops / total_stops * 100.0) if total_stops > 0 else 0.0

    transport_cost = active_vehicles * fixed_cost + total_distance_km * cost_per_km
    store_waste_cost = store_waste_crates * waste_unit_cost
    depot_waste_cost = depot_waste_crates * waste_unit_cost
    lateness_cost = total_lateness_min * late_penalty
    total_cost = transport_cost + store_waste_cost + depot_waste_cost + lateness_cost

    return {
        "instance_id": instance.get("instance_id", "unknown"),
        "date": instance.get("date", "N/A"),
        "method": plan.get("selected_method", "PLAN"),
        "active_vehicles": active_vehicles,
        "delivered_crates": round(total_crates, 2),
        "store_waste_crates": round(store_waste_crates, 2),
        "store_waste_rate_pct": round(store_waste_rate_pct, 2),
        "store_waste_cost_try": round(store_waste_cost, 2),
        "depot_waste_crates": round(depot_waste_crates, 2),
        "depot_waste_cost_try": round(depot_waste_cost, 2),
        "crates_below_min_rsl": round(crates_below_min_rsl, 2),
        "below_min_rsl_pct": round(below_min_rsl_pct, 2),
        "crates_sold_above_quality_limit": round(crates_sold_above_quality_limit, 2),
        "sold_above_quality_limit_pct": round(sold_above_limit_pct, 2),
        "total_distance_km": round(total_distance_km, 2),
        "transport_cost_try": round(transport_cost, 2),
        "late_stops": late_stops,
        "late_rate_pct": round(late_rate_pct, 2),
        "total_lateness_min": round(total_lateness_min, 2),
        "lateness_cost_try": round(lateness_cost, 2),
        "total_cost_try": round(total_cost, 2),
    }


# ---------------------------------------------------------------------------
# Auto-Scan Instances by Tier (small / medium / full / all)
# ---------------------------------------------------------------------------
def evaluate_instances(
    tier: str = "small",
    plans_dir: str = "plans",
    out_csv: str = "comparison_results.csv",
) -> None:
    if tier == "all":
        patterns = ["*_small.json", "*_medium.json", "*_full.json"]
    else:
        patterns = [f"*_{tier}.json"]

    json_files: List[str] = []
    for pat in patterns:
        json_files.extend(glob.glob(pat))
    json_files = sorted(set(json_files))

    if not json_files:
        print(f"Hic '{tier}' senaryo dosyasi bulunamadi!")
        print("-> Instance .json dosyalarini bu scriptle ayni klasore koyup tekrar calistirin,")
        print("   veya dahili Stage 2 demo testi icin `python evaluate_plan.py --demo` komutunu kullanin.")
        return

    print(f"Toplam {len(json_files)} adet senaryo ({tier}) bulundu. Stage 2 KPI degerlendirmesi baslatiliyor...")
    print("=" * 120)

    rows = []
    for file_path in json_files:
        with open(file_path, "r", encoding="utf-8") as f:
            instance = json.load(f)

        fifo_plan = build_fifo_baseline_plan(instance)
        fifo_res = evaluate_plan_against_instance(fifo_plan, instance)
        rows.append(fifo_res)

        plan_filename = f"plan_{os.path.basename(file_path)}"
        plan_path = os.path.join(plans_dir, plan_filename)
        if os.path.exists(plan_path):
            with open(plan_path, "r", encoding="utf-8") as pf:
                rsl_plan = json.load(pf)
            rsl_res = evaluate_plan_against_instance(rsl_plan, instance)
            rows.append(rsl_res)
            print(
                f"{file_path:<28} | FIFO: {fifo_res['total_cost_try']:>8.2f} TRY "
                f"(StoreW:{fifo_res['store_waste_crates']:>4.1f}, DepotW:{fifo_res['depot_waste_crates']:>4.1f}, SoldOK:{fifo_res['sold_above_quality_limit_pct']:>5.1f}%) "
                f"| RSL: {rsl_res['total_cost_try']:>8.2f} TRY "
                f"(StoreW:{rsl_res['store_waste_crates']:>4.1f}, DepotW:{rsl_res['depot_waste_crates']:>4.1f}, SoldOK:{rsl_res['sold_above_quality_limit_pct']:>5.1f}%)"
            )
        else:
            print(
                f"{file_path:<28} | FIFO: {fifo_res['total_cost_try']:>8.2f} TRY "
                f"(StoreW:{fifo_res['store_waste_crates']:>4.1f}, DepotW:{fifo_res['depot_waste_crates']:>4.1f}) "
                f"| RSL Plan: [{plan_path} bekleniyor]"
            )

    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("=" * 120)
        print(f"Tum Stage 2 KPI sonuclari '{out_csv}' dosyasina kaydedildi.")


def run_demo() -> None:
    """Built-in 6-store demo verifying all Stage 2 metrics (including Depot Waste & Sold Above Limit)."""
    demo_instance = {
        "instance_id": "demo_2025-07-28_small",
        "date": "2025-07-28",
        "nodes": ["DEPOT", "U01", "U02", "U03", "U04", "U05", "U06"],
        "product": {"min_rsl_at_delivery_days": 2.0},
        "depot_inventory": [
            {"lot_id": "L-OLD", "crates": 28, "production_time": "2025-07-24 14:00", "rsl_true_days": 1.40, "rsl_predicted_days": 1.50},
            {"lot_id": "L-MID", "crates": 40, "production_time": "2025-07-26 14:00", "rsl_true_days": 5.01, "rsl_predicted_days": 4.90},
            {"lot_id": "L-FRESH", "crates": 40, "production_time": "2025-07-27 14:00", "rsl_true_days": 7.03, "rsl_predicted_days": 6.95},
        ],
        "stores": [
            {"store_id": "U01", "order_crates": 15, "tw_open": "06:00", "tw_close": "10:00", "service_min_fixed": 5, "service_min_per_crate": 0.5, "cabinet_class": "good"},
            {"store_id": "U02", "order_crates": 13, "tw_open": "06:00", "tw_close": "10:00", "service_min_fixed": 5, "service_min_per_crate": 0.5, "cabinet_class": "average"},
            {"store_id": "U03", "order_crates": 12, "tw_open": "06:00", "tw_close": "10:00", "service_min_fixed": 5, "service_min_per_crate": 0.5, "cabinet_class": "good"},
            {"store_id": "U04", "order_crates": 14, "tw_open": "06:00", "tw_close": "10:00", "service_min_fixed": 5, "service_min_per_crate": 0.5, "cabinet_class": "poor"},
            {"store_id": "U05", "order_crates": 12, "tw_open": "06:00", "tw_close": "11:00", "service_min_fixed": 5, "service_min_per_crate": 0.5, "cabinet_class": "good"},
            {"store_id": "U06", "order_crates": 12, "tw_open": "06:00", "tw_close": "12:00", "service_min_fixed": 5, "service_min_per_crate": 0.5, "cabinet_class": "average"},
        ],
        "vehicles": [
            {"vehicle_id": "V1", "capacity_crates": 140, "fixed_cost_try": 1500.0, "cost_per_km_try": 14.0, "earliest_departure": "05:30"}
        ],
        "distance_km": [
            [0, 6, 9, 12, 14, 16, 18],
            [6, 0, 5, 8, 10, 12, 14],
            [9, 5, 0, 6, 8, 10, 12],
            [12, 8, 6, 0, 5, 7, 9],
            [14, 10, 8, 5, 0, 4, 6],
            [16, 12, 10, 7, 4, 0, 5],
            [18, 14, 12, 9, 6, 5, 0],
        ],
        "travel_time_min": [
            [0, 14, 21, 28, 32, 37, 42],
            [14, 0, 12, 18, 23, 28, 32],
            [21, 12, 0, 14, 18, 23, 28],
            [28, 18, 14, 0, 12, 16, 21],
            [32, 23, 18, 12, 0, 9, 14],
            [37, 28, 23, 16, 9, 0, 12],
            [42, 32, 28, 21, 14, 12, 0],
        ],
    }

    fifo_plan = build_fifo_baseline_plan(demo_instance)
    rsl_plan = {
        "instance_id": demo_instance["instance_id"],
        "date": demo_instance["date"],
        "selected_method": "EXACT_CBC (IE-2 RSL)",
        "routes": fifo_plan["routes"],
        "allocations": [
            {"store_id": "U01", "vehicle_id": "V1", "lot_id": "L-MID", "crates": 15},
            {"store_id": "U02", "vehicle_id": "V1", "lot_id": "L-MID", "crates": 13},
            {"store_id": "U03", "vehicle_id": "V1", "lot_id": "L-MID", "crates": 12},
            {"store_id": "U04", "vehicle_id": "V1", "lot_id": "L-FRESH", "crates": 14},
            {"store_id": "U05", "vehicle_id": "V1", "lot_id": "L-FRESH", "crates": 12},
            {"store_id": "U06", "vehicle_id": "V1", "lot_id": "L-FRESH", "crates": 12},
        ],
    }

    f_res = evaluate_plan_against_instance(fifo_plan, demo_instance)
    r_res = evaluate_plan_against_instance(rsl_plan, demo_instance)
    print("=== ENG499 IE-3 Evaluation Script — Stage 2 Full Metrics Demo ===")
    for label, res in [("FIFO Baseline", f_res), ("IE-2 RSL Plan", r_res)]:
        print(
            f"{label} -> Store Waste: {res['store_waste_crates']} cr ({res['store_waste_rate_pct']}%), "
            f"Depot Waste: {res['depot_waste_crates']} cr, "
            f"Below Min RSL: {res['crates_below_min_rsl']} cr, "
            f"Sold Above Quality Limit: {res['crates_sold_above_quality_limit']} cr ({res['sold_above_quality_limit_pct']}%), "
            f"Dist: {res['total_distance_km']} km, Late: {res['total_lateness_min']} min, "
            f"Total Cost: {res['total_cost_try']} TRY"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="ENG499 IE-3 Evaluator (Stage 1 & Stage 2 Full KPIs)")
    parser.add_argument("--tier", default="small", choices=["small", "medium", "full", "all"], help="Instance tier to scan")
    parser.add_argument("--plans-dir", default="plans", help="Directory containing IE-2 plan_*.json files")
    parser.add_argument("--out", default="comparison_results.csv", help="Output CSV filename")
    parser.add_argument("--demo", action="store_true", help="Run built-in 6-store demo")
    args = parser.parse_args()

    if args.demo:
        run_demo()
    else:
        evaluate_instances(tier=args.tier, plans_dir=args.plans_dir, out_csv=args.out)


if __name__ == "__main__":
    main()
