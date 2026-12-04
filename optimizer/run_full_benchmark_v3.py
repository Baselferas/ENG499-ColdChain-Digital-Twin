"""
ENG499 - IE-2 Distribution Optimization (v3)
============================================
Shelf-life-aware lot allocation + VRPTW for the cold-chain digital twin.

Changes from v2 (results of the exact model are unchanged):
  * The shelf-life penalty is named correctly: it implements FEFO (first-expired-first-out),
    not FIFO. A FIFO policy (oldest production first) is available for the baseline comparison.
  * Heuristic v3: regret-2 and multi-start cheapest insertion over vehicle subsets, ejection
    repair, inter-route relocate/swap and intra-route 2-opt. v2 is kept as
    solve_vrptw_rsl_heuristic_v2 so the earlier benchmark can be reproduced.
  * Every plan is checked: all stores served, capacity and time windows respected.
    A store that cannot be routed is reported, never silently dropped.
  * The exported plan is the best feasible plan found (exact or heuristic).
  * Plans and the CSV carry the cost breakdown (fixed, travel, FEFO penalty), km,
    load, departure and return times.

Usage:
  python run_full_benchmark_v3.py                      # FEFO, CBC 20 s / 10 s (as in v2)
  python run_full_benchmark_v3.py --policy FIFO        # baseline allocation rule
  python run_full_benchmark_v3.py --tl-full 300        # longer exact runs for full instances
"""
import argparse
import csv
import glob
import itertools
import json
import math
import os
import random
import time
from ortools.linear_solver import pywraplp


def hhmm_to_minutes(time_str: str) -> float:
    hours, minutes = map(int, time_str.split(":"))
    return hours * 60.0 + minutes


def minutes_to_hhmm(mins: float) -> str:
    total = int(round(mins))
    h = (total // 60) % 24
    m = total % 60
    return f"{h:02d}:{m:02d}"


def build_route_details(route_node_indices, arrival_times, nodes):
    stops = []
    route_str_parts = ["DEPOT"]
    for idx in route_node_indices[1:-1]:
        arr_min = arrival_times.get(idx, 0.0)
        arr_str = minutes_to_hhmm(arr_min)
        stops.append({
            "node": nodes[idx],
            "arrival_time": arr_str,
            "arrival_minutes": round(arr_min, 2),
        })
        route_str_parts.append(f"{nodes[idx]}({arr_str})")
    route_str_parts.append("DEPOT")
    return " -> ".join(route_str_parts), stops


def evaluate_single_route(route, veh, dist_mat, time_mat, tw_open, tw_close, service_time):
    """Checks time window feasibility and returns (feasible, total_cost, arrival_dict, route_nodes)."""
    if not route:
        return True, 0.0, {}, [0, 0]

    curr_time = hhmm_to_minutes(veh.get("earliest_departure", "05:00"))
    prev_node = 0
    total_dist = 0.0
    arr_times = {}
    route_nodes = [0]

    for s_idx in route:
        curr_node = s_idx + 1
        total_dist += dist_mat[prev_node][curr_node]
        arr = curr_time + time_mat[prev_node][curr_node]
        if arr > tw_close[s_idx] + 1e-6:
            return False, math.inf, {}, []
        start_service = max(arr, tw_open[s_idx])
        arr_times[curr_node] = start_service
        curr_time = start_service + service_time[s_idx]
        route_nodes.append(curr_node)
        prev_node = curr_node

    total_dist += dist_mat[prev_node][0]
    route_nodes.append(0)
    cost = veh["fixed_cost_try"] + veh["cost_per_km_try"] * total_dist
    return True, cost, arr_times, route_nodes


def two_opt_route(route, veh, dist_mat, time_mat, tw_open, tw_close, service_time):
    """Applies 2-opt local search on a single vehicle route while preserving time windows."""
    if len(route) < 3:
        return route
    best_route = list(route)
    _, best_cost, _, _ = evaluate_single_route(
        best_route, veh, dist_mat, time_mat, tw_open, tw_close, service_time
    )
    improved = True
    while improved:
        improved = False
        for i in range(len(best_route) - 1):
            for j in range(i + 1, len(best_route)):
                candidate = best_route[:i] + best_route[i : j + 1][::-1] + best_route[j + 1 :]
                feas, cand_cost, _, _ = evaluate_single_route(
                    candidate, veh, dist_mat, time_mat, tw_open, tw_close, service_time
                )
                if feas and cand_cost + 1e-6 < best_cost:
                    best_route = candidate
                    best_cost = cand_cost
                    improved = True
    return best_route


def solve_vrptw_rsl_exact(data: dict, alpha: float = 1.0, time_limit_sec: int = 20):
    solver = pywraplp.Solver.CreateSolver("CBC")
    if not solver:
        return None

    solver.SetTimeLimit(time_limit_sec * 1000)

    nodes = data["nodes"]
    num_nodes = len(nodes)
    store_indices = list(range(1, num_nodes))

    stores = data["stores"]
    lots = data["depot_inventory"]
    vehicles = data["vehicles"]
    dist_mat = data["distance_km"]
    time_mat = data["travel_time_min"]

    min_rsl = data.get("product", {}).get("min_rsl_at_delivery_days", 2.0)

    num_stores = len(stores)
    num_lots = len(lots)
    num_vehicles = len(vehicles)

    service_time = [
        s["service_min_fixed"] + s["service_min_per_crate"] * s["order_crates"]
        for s in stores
    ]
    tw_open = [hhmm_to_minutes(s["tw_open"]) for s in stores]
    tw_close = [hhmm_to_minutes(s["tw_close"]) for s in stores]
    demands = [s["order_crates"] for s in stores]

    valid_lot = [
        1 if l.get("rsl_predicted_days", l.get("rsl_true_days", 0.0)) >= min_rsl else 0
        for l in lots
    ]
    rsl_vals = [
        l.get("rsl_predicted_days", l.get("rsl_true_days", 0.0)) for l in lots
    ]
    lot_caps = [l["crates"] for l in lots]

    max_tw_close = max(tw_close) if tw_close else 1440.0
    max_travel = max(max(row) for row in time_mat) if time_mat else 0.0
    max_service = max(service_time) if service_time else 0.0
    big_m = max_tw_close + max_travel + max_service + 60.0

    x = {
        (i, j, v): solver.BoolVar(f"x_{i}_{j}_{v}")
        for v in range(num_vehicles)
        for i in range(num_nodes)
        for j in range(num_nodes)
        if i != j
    }
    u = [solver.BoolVar(f"u_{v}") for v in range(num_vehicles)]
    z = {
        (s, v): solver.BoolVar(f"z_{s}_{v}")
        for s in range(num_stores)
        for v in range(num_vehicles)
    }
    y = {
        (s, l): solver.IntVar(
            0,
            min(demands[s], lot_caps[l]) if valid_lot[l] else 0,
            f"y_{s}_{l}",
        )
        for s in range(num_stores)
        for l in range(num_lots)
    }

    w = {}
    for v in range(num_vehicles):
        dep_min = hhmm_to_minutes(vehicles[v].get("earliest_departure", "05:00"))
        w[0, v] = solver.NumVar(dep_min, max_tw_close, f"w_0_{v}")
        for s in range(num_stores):
            node_idx = s + 1
            w[node_idx, v] = solver.NumVar(tw_open[s], tw_close[s], f"w_{node_idx}_{v}")

    for s in range(num_stores):
        solver.Add(sum(y[s, l] for l in range(num_lots)) == demands[s])

    for l in range(num_lots):
        solver.Add(sum(y[s, l] for s in range(num_stores)) <= lot_caps[l])
        for s in range(num_stores):
            solver.Add(y[s, l] <= demands[s] * valid_lot[l])

    for s in range(num_stores):
        solver.Add(sum(z[s, v] for v in range(num_vehicles)) == 1)
        solver.Add(
            sum(y[s, l] for l in range(num_lots))
            == demands[s] * sum(z[s, v] for v in range(num_vehicles))
        )

    for v in range(num_vehicles):
        cap_v = vehicles[v]["capacity_crates"]
        dep_min = hhmm_to_minutes(vehicles[v].get("earliest_departure", "05:00"))

        solver.Add(sum(x[0, j, v] for j in store_indices) == u[v])
        solver.Add(sum(x[i, 0, v] for i in store_indices) == u[v])

        for s in range(num_stores):
            curr = s + 1
            inflow = sum(x[i, curr, v] for i in range(num_nodes) if i != curr)
            outflow = sum(x[curr, j, v] for j in range(num_nodes) if j != curr)
            solver.Add(inflow == outflow)
            solver.Add(outflow == z[s, v])

        solver.Add(
            sum(demands[s] * z[s, v] for s in range(num_stores)) <= cap_v * u[v]
        )

        for s in range(num_stores):
            j_node = s + 1
            solver.Add(
                dep_min + time_mat[0][j_node] - big_m * (1 - x[0, j_node, v])
                <= w[j_node, v]
            )
            for s2 in range(num_stores):
                if s != s2:
                    i_node = s + 1
                    j2_node = s2 + 1
                    solver.Add(
                        w[i_node, v]
                        + service_time[s]
                        + time_mat[i_node][j2_node]
                        - big_m * (1 - x[i_node, j2_node, v])
                        <= w[j2_node, v]
                    )

    fixed_cost_expr = sum(
        vehicles[v]["fixed_cost_try"] * u[v] for v in range(num_vehicles)
    )
    travel_cost_expr = sum(
        vehicles[v]["cost_per_km_try"] * dist_mat[i][j] * x[i, j, v]
        for v in range(num_vehicles)
        for i in range(num_nodes)
        for j in range(num_nodes)
        if i != j
    )
    fefo_penalty_expr = alpha * sum(
        rsl_vals[l] * y[s, l]
        for s in range(num_stores)
        for l in range(num_lots)
    )

    solver.Minimize(fixed_cost_expr + travel_cost_expr + fefo_penalty_expr)

    start_time = time.time()
    status = solver.Solve()
    solve_time = time.time() - start_time

    status_map = {
        pywraplp.Solver.OPTIMAL: "OPTIMAL",
        pywraplp.Solver.FEASIBLE: "FEASIBLE",
        pywraplp.Solver.INFEASIBLE: "INFEASIBLE",
        pywraplp.Solver.UNBOUNDED: "UNBOUNDED",
        pywraplp.Solver.ABNORMAL: "ABNORMAL",
        pywraplp.Solver.NOT_SOLVED: "NOT_SOLVED",
    }

    has_sol = status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE)
    result = {
        "method": "EXACT_CBC",
        "instance_id": data.get("instance_id", "unknown"),
        "date": data.get("date"),
        "status": status_map.get(status, str(status)),
        "objective_value": solver.Objective().Value() if has_sol else None,
        "solve_time_sec": solve_time,
        "vehicles_used": int(round(sum(u[v].solution_value() for v in range(num_vehicles)))) if has_sol else 0,
        "routes": [],
        "allocations": [],
        "route_indices": {},
    }

    if has_sol:
        store_to_vehicle = {}
        for s in range(num_stores):
            for v in range(num_vehicles):
                if z[s, v].solution_value() > 0.5:
                    store_to_vehicle[stores[s]["store_id"]] = vehicles[v]["vehicle_id"]

        for v in range(num_vehicles):
            if u[v].solution_value() > 0.5:
                route_indices = [0]
                arr_times = {}
                curr = 0
                visited = {0}
                while True:
                    next_node = None
                    for j in range(num_nodes):
                        if (
                            j != curr
                            and j not in visited
                            and (curr, j, v) in x
                            and x[curr, j, v].solution_value() > 0.5
                        ):
                            next_node = j
                            break
                    if next_node is None or next_node == 0:
                        route_indices.append(0)
                        break
                    arr_times[next_node] = w[next_node, v].solution_value()
                    route_indices.append(next_node)
                    visited.add(next_node)
                    curr = next_node
                route_str, stops = build_route_details(route_indices, arr_times, nodes)
                result["routes"].append({
                    "vehicle_id": vehicles[v]["vehicle_id"],
                    "route": route_str,
                    "stops": stops,
                })
                result["route_indices"][v] = [k - 1 for k in route_indices[1:-1]]

        for s in range(num_stores):
            sid = stores[s]["store_id"]
            for l in range(num_lots):
                qty = int(round(y[s, l].solution_value()))
                if qty > 0:
                    result["allocations"].append({
                        "store_id": sid,
                        "vehicle_id": store_to_vehicle.get(sid),
                        "lot_id": lots[l]["lot_id"],
                        "crates": qty,
                        "rsl_pred": rsl_vals[l],
                    })

    return result


def solve_vrptw_rsl_heuristic_v2(data: dict, alpha: float = 1.0):
    """Improved Heuristic: TW-feasible Insertion + Route Consolidation (Merge) + 2-Opt Local Search."""
    start_time = time.time()

    nodes = data["nodes"]
    stores = data["stores"]
    lots = data["depot_inventory"]
    vehicles = data["vehicles"]
    dist_mat = data["distance_km"]
    time_mat = data["travel_time_min"]
    min_rsl = data.get("product", {}).get("min_rsl_at_delivery_days", 2.0)

    num_stores = len(stores)
    service_time = [
        s["service_min_fixed"] + s["service_min_per_crate"] * s["order_crates"]
        for s in stores
    ]
    tw_open = [hhmm_to_minutes(s["tw_open"]) for s in stores]
    tw_close = [hhmm_to_minutes(s["tw_close"]) for s in stores]
    demands = [s["order_crates"] for s in stores]

    # Sort vehicles largest capacity first so fewer vehicles are opened
    veh_indices_sorted = sorted(
        range(len(vehicles)),
        key=lambda idx: (-vehicles[idx]["capacity_crates"], vehicles[idx]["fixed_cost_try"]),
    )

    store_order = sorted(
        range(num_stores), key=lambda s: (tw_close[s], tw_open[s], -demands[s])
    )
    vehicle_routes = [[] for _ in vehicles]
    vehicle_loads = [0 for _ in vehicles]

    # Step 1: Time-window feasible cheapest insertion
    for s_idx in store_order:
        best_v = None
        best_pos = None
        best_delta = math.inf

        for v_idx in veh_indices_sorted:
            veh = vehicles[v_idx]
            if vehicle_loads[v_idx] + demands[s_idx] > veh["capacity_crates"]:
                continue
            route = vehicle_routes[v_idx]
            _, old_cost, _, _ = evaluate_single_route(
                route, veh, dist_mat, time_mat, tw_open, tw_close, service_time
            )
            for pos in range(len(route) + 1):
                candidate = route[:pos] + [s_idx] + route[pos:]
                feas, new_cost, _, _ = evaluate_single_route(
                    candidate, veh, dist_mat, time_mat, tw_open, tw_close, service_time
                )
                if feas:
                    delta = new_cost - old_cost
                    if delta < best_delta:
                        best_delta = delta
                        best_v = v_idx
                        best_pos = pos

        if best_v is not None:
            vehicle_routes[best_v].insert(best_pos, s_idx)
            vehicle_loads[best_v] += demands[s_idx]

    # Step 2: Route consolidation (eliminate redundant vehicles by merging routes)
    merged = True
    while merged:
        merged = False
        active_vs = [v for v in veh_indices_sorted if len(vehicle_routes[v]) > 0]
        # Try emptying smaller-load vehicles into other active vehicles
        active_vs_by_load = sorted(active_vs, key=lambda v: vehicle_loads[v])
        for src_v in active_vs_by_load:
            src_stores = list(vehicle_routes[src_v])
            if not src_stores:
                continue
            temp_routes = [list(r) for r in vehicle_routes]
            temp_loads = list(vehicle_loads)
            temp_routes[src_v] = []
            temp_loads[src_v] = 0

            all_inserted = True
            for s_idx in src_stores:
                best_dst = None
                best_pos = None
                best_delta = math.inf
                for dst_v in active_vs:
                    if dst_v == src_v or len(temp_routes[dst_v]) == 0:
                        continue
                    veh = vehicles[dst_v]
                    if temp_loads[dst_v] + demands[s_idx] > veh["capacity_crates"]:
                        continue
                    _, old_c, _, _ = evaluate_single_route(
                        temp_routes[dst_v], veh, dist_mat, time_mat, tw_open, tw_close, service_time
                    )
                    for pos in range(len(temp_routes[dst_v]) + 1):
                        cand = temp_routes[dst_v][:pos] + [s_idx] + temp_routes[dst_v][pos:]
                        feas, new_c, _, _ = evaluate_single_route(
                            cand, veh, dist_mat, time_mat, tw_open, tw_close, service_time
                        )
                        if feas and (new_c - old_c) < best_delta:
                            best_delta = new_c - old_c
                            best_dst = dst_v
                            best_pos = pos
                if best_dst is None:
                    all_inserted = False
                    break
                temp_routes[best_dst].insert(best_pos, s_idx)
                temp_loads[best_dst] += demands[s_idx]

            if all_inserted:
                vehicle_routes = temp_routes
                vehicle_loads = temp_loads
                merged = True
                break

    # Step 3: 2-opt local search on every active vehicle route
    for v_idx in range(len(vehicles)):
        if len(vehicle_routes[v_idx]) >= 3:
            vehicle_routes[v_idx] = two_opt_route(
                vehicle_routes[v_idx],
                vehicles[v_idx],
                dist_mat,
                time_mat,
                tw_open,
                tw_close,
                service_time,
            )

    # Build final schedule & allocations
    store_to_vehicle = {}
    total_route_cost = 0.0
    routes_out = []
    vehicles_used = 0

    for v_idx, veh in enumerate(vehicles):
        route = vehicle_routes[v_idx]
        if not route:
            continue
        vehicles_used += 1
        _, r_cost, arr_times, route_nodes = evaluate_single_route(
            route, veh, dist_mat, time_mat, tw_open, tw_close, service_time
        )
        total_route_cost += r_cost
        for s_idx in route:
            store_to_vehicle[stores[s_idx]["store_id"]] = veh["vehicle_id"]

        route_str, stops = build_route_details(route_nodes, arr_times, nodes)
        routes_out.append({
            "vehicle_id": veh["vehicle_id"],
            "route": route_str,
            "stops": stops,
        })

    allocations, fifo_penalty, _ = allocate_lots(
        stores, lots, min_rsl, alpha, store_to_vehicle, policy="FEFO"
    )
    solve_time = time.time() - start_time
    total_obj = total_route_cost + fifo_penalty

    return {
        "method": "HEURISTIC_V2",
        "instance_id": data.get("instance_id", "unknown"),
        "date": data.get("date"),
        "status": "FEASIBLE",
        "objective_value": total_obj,
        "solve_time_sec": solve_time,
        "vehicles_used": vehicles_used,
        "routes": routes_out,
        "allocations": allocations,
    }




# ----------------------------------------------------------------------------------------
# Lot allocation (stage 1)
# ----------------------------------------------------------------------------------------
def _rsl(lot):
    return lot.get("rsl_predicted_days", lot.get("rsl_true_days", 0.0))


def allocate_lots(stores, lots, min_rsl, alpha, store_to_vehicle, policy="FEFO", served=None):
    """Greedy allocation of depot lots to store orders.

    FEFO: lots in ascending order of predicted RSL. Because the penalty alpha*sum(R_l*y_sl)
    depends only on how many crates leave each lot, this greedy rule is optimal for it.
    FIFO: lots in ascending order of production time (current practice, baseline).
    Lots with RSL below min_rsl are never allocated. Returns (allocations, penalty, unmet).
    """
    valid = [i for i, l in enumerate(lots) if _rsl(l) >= min_rsl]
    if policy.upper() == "FIFO":
        order = sorted(valid, key=lambda i: lots[i].get("production_time", ""))
    else:
        order = sorted(valid, key=lambda i: _rsl(lots[i]))
    remaining = {i: lots[i]["crates"] for i in valid}
    allocations, penalty, unmet = [], 0.0, {}
    for store in stores:
        sid = store["store_id"]
        if served is not None and sid not in served:
            continue
        need = store["order_crates"]
        for i in order:
            if need <= 0:
                break
            take = min(need, remaining[i])
            if take > 0:
                remaining[i] -= take
                need -= take
                penalty += alpha * _rsl(lots[i]) * take
                allocations.append({
                    "store_id": sid,
                    "vehicle_id": store_to_vehicle.get(sid),
                    "lot_id": lots[i]["lot_id"],
                    "crates": take,
                    "rsl_pred": _rsl(lots[i]),
                    "rsl_true": lots[i].get("rsl_true_days"),
                })
        if need > 0:
            unmet[sid] = need
    return allocations, penalty, unmet


def allocate_lots_fifo(stores, lots, min_rsl, alpha, store_to_vehicle):
    """Kept for backward compatibility with v2 callers. Note: v2 sorted by RSL, i.e. FEFO."""
    a, p, _ = allocate_lots(stores, lots, min_rsl, alpha, store_to_vehicle, policy="FEFO")
    return a, p


# ----------------------------------------------------------------------------------------
# Heuristic v3 (stage 2: routing)
# ----------------------------------------------------------------------------------------
class _Ctx:
    def __init__(self, data):
        st = data["stores"]
        self.stores = st
        self.svc = [s["service_min_fixed"] + s["service_min_per_crate"] * s["order_crates"] for s in st]
        self.op = [hhmm_to_minutes(s["tw_open"]) for s in st]
        self.cl = [hhmm_to_minutes(s["tw_close"]) for s in st]
        self.dem = [s["order_crates"] for s in st]
        self.veh = data["vehicles"]
        self.D = data["distance_km"]
        self.T = data["travel_time_min"]

    def cost(self, route, v):
        if not route:
            return True, 0.0
        if sum(self.dem[s] for s in route) > self.veh[v]["capacity_crates"]:
            return False, math.inf
        feas, c, _, _ = evaluate_single_route(route, self.veh[v], self.D, self.T, self.op, self.cl, self.svc)
        return feas, c

    def total(self, routes):
        return sum(self.cost(r, v)[1] for v, r in routes.items())


def _best_insertion(ctx, routes, s, vehs):
    opts = []
    for v in vehs:
        r = routes[v]
        if sum(ctx.dem[x] for x in r) + ctx.dem[s] > ctx.veh[v]["capacity_crates"]:
            continue
        old = ctx.cost(r, v)[1]
        best_v = None
        for p in range(len(r) + 1):
            f, c = ctx.cost(r[:p] + [s] + r[p:], v)
            if f and (best_v is None or c - old < best_v[0]):
                best_v = (c - old, v, p)
        if best_v:
            opts.append(best_v)
    opts.sort()
    return opts


def _construct_sequential(ctx, order, vehs):
    routes = {v: [] for v in vehs}
    unserved = []
    for s in order:
        opts = _best_insertion(ctx, routes, s, vehs)
        if not opts:
            unserved.append(s)
        else:
            _, v, p = opts[0]
            routes[v].insert(p, s)
    return routes, unserved


def _construct_regret(ctx, vehs):
    routes = {v: [] for v in vehs}
    todo = set(range(len(ctx.stores)))
    while todo:
        pick = None
        for s in todo:
            opts = _best_insertion(ctx, routes, s, vehs)
            if not opts:
                return routes, sorted(todo)
            regret = opts[1][0] - opts[0][0] if len(opts) > 1 else 1e9
            if pick is None or regret > pick[0]:
                pick = (regret, s, opts[0])
        _, s, (_, v, p) = pick
        routes[v].insert(p, s)
        todo.discard(s)
    return routes, []


def _repair(ctx, routes, unserved, vehs):
    """One-level ejection chain for stores that could not be inserted."""
    for s in list(unserved):
        done = False
        for a in vehs:
            for i, t in enumerate(routes[a]):
                ra = routes[a][:i] + routes[a][i + 1:]
                for p in range(len(ra) + 1):
                    ra2 = ra[:p] + [s] + ra[p:]
                    if not ctx.cost(ra2, a)[0]:
                        continue
                    for b in vehs:
                        rb = ra2 if b == a else routes[b]
                        for q in range(len(rb) + 1):
                            rb2 = rb[:q] + [t] + rb[q:]
                            if ctx.cost(rb2, b)[0]:
                                if b == a:
                                    routes[a] = rb2
                                else:
                                    routes[a], routes[b] = ra2, rb2
                                unserved.remove(s)
                                done = True
                                break
                        if done:
                            break
                    if done:
                        break
                if done:
                    break
            if done:
                break
    return routes, unserved


def _local_search(ctx, routes):
    vs = list(routes)
    improved = True
    while improved:
        improved = False
        # inter-route relocate
        for a in vs:
            for i in range(len(routes[a])):
                s = routes[a][i]
                ca0 = ctx.cost(routes[a], a)[1]
                ra = routes[a][:i] + routes[a][i + 1:]
                fa, ca = ctx.cost(ra, a)
                if not fa:
                    continue
                for b in vs:
                    if b == a:
                        continue
                    cb0 = ctx.cost(routes[b], b)[1]
                    for p in range(len(routes[b]) + 1):
                        rb = routes[b][:p] + [s] + routes[b][p:]
                        fb, cb = ctx.cost(rb, b)
                        if fb and ca + cb < ca0 + cb0 - 1e-6:
                            routes[a], routes[b] = ra, rb
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue
        # inter-route swap
        for a, b in itertools.combinations(vs, 2):
            base = ctx.cost(routes[a], a)[1] + ctx.cost(routes[b], b)[1]
            for i in range(len(routes[a])):
                for j in range(len(routes[b])):
                    ra, rb = routes[a][:], routes[b][:]
                    ra[i], rb[j] = rb[j], ra[i]
                    fa, ca = ctx.cost(ra, a)
                    fb, cb = ctx.cost(rb, b)
                    if fa and fb and ca + cb < base - 1e-6:
                        routes[a], routes[b] = ra, rb
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue
        # intra-route 2-opt
        for v in vs:
            if len(routes[v]) >= 3:
                nr = two_opt_route(routes[v], ctx.veh[v], ctx.D, ctx.T, ctx.op, ctx.cl, ctx.svc)
                if ctx.cost(nr, v)[1] < ctx.cost(routes[v], v)[1] - 1e-6:
                    routes[v] = nr
                    improved = True
    return routes


def route_heuristic_v3(data, n_random=60, seed=0):
    """Returns ({vehicle_index: [store indices]}, unserved store indices)."""
    ctx = _Ctx(data)
    n = len(ctx.stores)
    rng = random.Random(seed)
    orders = [
        sorted(range(n), key=lambda s: (ctx.cl[s], ctx.op[s], -ctx.dem[s])),   # earliest due time
        sorted(range(n), key=lambda s: -ctx.D[0][s + 1]),                     # farthest first
        sorted(range(n), key=lambda s: -ctx.dem[s]),                          # largest order first
    ]
    for _ in range(n_random):
        o = list(range(n))
        rng.shuffle(o)
        orders.append(o)
    best = None
    fewest_unserved = None
    for k in range(1, len(ctx.veh) + 1):
        for vehs in itertools.combinations(range(len(ctx.veh)), k):
            if sum(ctx.veh[v]["capacity_crates"] for v in vehs) < sum(ctx.dem):
                continue
            starts = [_construct_regret(ctx, vehs)] + [_construct_sequential(ctx, o, vehs) for o in orders]
            for routes, uns in starts:
                if uns:
                    routes, uns = _repair(ctx, routes, list(uns), vehs)
                if uns:
                    if fewest_unserved is None or len(uns) < len(fewest_unserved[1]):
                        fewest_unserved = ({v: r[:] for v, r in routes.items()}, list(uns))
                    continue
                routes = _local_search(ctx, routes)
                c = ctx.total(routes)
                if best is None or c < best[0] - 1e-6:
                    best = (c, {v: r[:] for v, r in routes.items()})
    if best is not None:
        return best[1], []
    return fewest_unserved if fewest_unserved else ({}, list(range(n)))


# ----------------------------------------------------------------------------------------
# Plan summary, feasibility check and solvers' common output
# ----------------------------------------------------------------------------------------
def summarize_plan(data, route_indices, method, status, solve_time, alpha=1.0, policy="FEFO", unserved_idx=()):
    """Builds routes, allocations, cost breakdown and a feasibility report from routes given
    as {vehicle_index: [store indices]}. Used for every solver so all plans are comparable."""
    nodes = data["nodes"]
    stores = data["stores"]
    vehicles = data["vehicles"]
    ctx = _Ctx(data)
    min_rsl = data.get("product", {}).get("min_rsl_at_delivery_days", 2.0)
    routes_out, store_to_vehicle = [], {}
    fixed = travel = km_total = 0.0
    violations = []
    for v in sorted(route_indices, key=int):
        r = route_indices[v]
        v = int(v)
        if not r:
            continue
        veh = vehicles[v]
        load = sum(ctx.dem[s] for s in r)
        if load > veh["capacity_crates"]:
            violations.append(f"capacity {veh['vehicle_id']}: {load}>{veh['capacity_crates']}")
        t = hhmm_to_minutes(veh.get("earliest_departure", "05:00"))
        dep = t
        prev, km, stops = 0, 0.0, []
        for s in r:
            node = s + 1
            km += ctx.D[prev][node]
            arr = t + ctx.T[prev][node]
            if arr > ctx.cl[s] + 1e-6:
                violations.append(f"time window {stores[s]['store_id']}: arrival {minutes_to_hhmm(arr)}")
            start = max(arr, ctx.op[s])
            t = start + ctx.svc[s]
            stops.append({
                "node": nodes[node],
                "arrival_time": minutes_to_hhmm(arr),
                "arrival_minutes": round(arr, 2),
                "service_start": minutes_to_hhmm(start),
                "departure_time": minutes_to_hhmm(t),
                "crates": ctx.dem[s],
            })
            store_to_vehicle[stores[s]["store_id"]] = veh["vehicle_id"]
            prev = node
        km += ctx.D[prev][0]
        ret = t + ctx.T[prev][0]
        f_cost, t_cost = veh["fixed_cost_try"], veh["cost_per_km_try"] * km
        fixed += f_cost
        travel += t_cost
        km_total += km
        routes_out.append({
            "vehicle_id": veh["vehicle_id"],
            "route": " -> ".join(["DEPOT"] + [f"{st['node']}({st['service_start']})" for st in stops] + ["DEPOT"]),
            "stops": stops,
            "departure_time": minutes_to_hhmm(dep),
            "return_time": minutes_to_hhmm(ret),
            "load_crates": load,
            "km": round(km, 2),
            "cost_try": round(f_cost + t_cost, 2),
        })
    served = set(store_to_vehicle)
    unserved = [s["store_id"] for s in stores if s["store_id"] not in served]
    allocations, penalty, unmet = allocate_lots(
        stores, data["depot_inventory"], min_rsl, alpha, store_to_vehicle, policy=policy, served=served)
    if unserved:
        violations.append("unserved stores: " + ", ".join(unserved))
    if unmet:
        violations.append("stock shortage: " + ", ".join(f"{k}:{v}" for k, v in unmet.items()))
    feasible = not violations
    return {
        "method": method,
        "instance_id": data.get("instance_id", "unknown"),
        "date": data.get("date"),
        "status": status if feasible else "INFEASIBLE_PLAN",
        "allocation_policy": policy,
        "objective_value": fixed + travel + penalty,
        "cost_breakdown": {
            "fixed_cost_try": round(fixed, 2),
            "travel_cost_try": round(travel, 2),
            "route_cost_try": round(fixed + travel, 2),
            "shelf_life_penalty": round(penalty, 2),
            "total_km": round(km_total, 2),
        },
        "solve_time_sec": solve_time,
        "vehicles_used": len(routes_out),
        "feasible": feasible,
        "violations": violations,
        "routes": routes_out,
        "allocations": allocations,
    }


def solve_vrptw_rsl_heuristic_improved(data, alpha=1.0, policy="FEFO"):
    """Heuristic v3 (name kept so existing callers keep working)."""
    t0 = time.time()
    routes, unserved = route_heuristic_v3(data)
    return summarize_plan(data, routes, "HEURISTIC_V3", "FEASIBLE", time.time() - t0, alpha, policy, unserved)


def exact_plan(data, alpha=1.0, time_limit_sec=20, policy="FEFO"):
    res = solve_vrptw_rsl_exact(data, alpha=alpha, time_limit_sec=time_limit_sec)
    if res is None:
        return None
    if res["objective_value"] is None:
        return {"method": "EXACT_CBC", "status": res["status"], "objective_value": None,
                "solve_time_sec": res["solve_time_sec"], "vehicles_used": 0, "feasible": False,
                "cost_breakdown": None, "routes": [], "allocations": [], "violations": ["no solution"],
                "instance_id": res["instance_id"], "date": res["date"], "allocation_policy": policy}
    plan = summarize_plan(data, res["route_indices"], "EXACT_CBC", res["status"], res["solve_time_sec"], alpha, policy)
    plan["solver_objective"] = res["objective_value"]
    return plan


# ----------------------------------------------------------------------------------------
# Export and benchmark
# ----------------------------------------------------------------------------------------
def choose_plan(*plans):
    ok = [p for p in plans if p and p.get("feasible")]
    return min(ok, key=lambda p: p["objective_value"]) if ok else next((p for p in plans if p), None)


def export_plan(plan_dir, filename, exact_res, heur_res):
    chosen = choose_plan(exact_res, heur_res)
    if chosen is None:
        return None
    out_path = os.path.join(plan_dir, f"plan_{os.path.splitext(os.path.basename(filename))[0]}.json")
    payload = dict(chosen)
    payload["selected_method"] = chosen["method"]
    payload["objective_value"] = round(chosen["objective_value"], 4) if chosen["objective_value"] is not None else None
    payload["solve_time_sec"] = round(chosen["solve_time_sec"], 6)
    payload["benchmark_comparison"] = {
        "exact_status": exact_res["status"] if exact_res else None,
        "exact_objective": round(exact_res["objective_value"], 4) if exact_res and exact_res["objective_value"] is not None else None,
        "exact_time_sec": round(exact_res["solve_time_sec"], 6) if exact_res else None,
        "heuristic_objective": round(heur_res["objective_value"], 4) if heur_res else None,
        "heuristic_time_sec": round(heur_res["solve_time_sec"], 6) if heur_res else None,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return chosen


def run_full_benchmark(folder=".", policy="FEFO", tl_small=20, tl_full=10, skip_exact=False):
    all_files = sorted(f for f in glob.glob(os.path.join(folder, "*.json"))
                       if f.endswith(("_small.json", "_medium.json", "_full.json"))
                       and not os.path.basename(f).startswith("plan_"))
    if not all_files:
        print("No instance (*.json) files found.")
        return
    plan_dir = os.path.join(folder, "plans")
    os.makedirs(plan_dir, exist_ok=True)
    records = []
    for path in all_files:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        name = os.path.basename(path)
        tl = tl_full if name.endswith("_full.json") else tl_small
        ex = None if skip_exact else exact_plan(data, time_limit_sec=tl, policy=policy)
        he = solve_vrptw_rsl_heuristic_improved(data, policy=policy)
        chosen = export_plan(plan_dir, name, ex, he)
        ex_route = ex["cost_breakdown"]["route_cost_try"] if ex and ex.get("cost_breakdown") else None
        he_route = he["cost_breakdown"]["route_cost_try"]
        gap = 100.0 * (he_route - ex_route) / ex_route if ex_route else None
        print(f"{name:<34} exact {ex['status'] if ex else '-':<11} {ex_route if ex_route else 'N/A':>9} | "
              f"heur {he_route:>9.2f} ({he['vehicles_used']}v, {he['solve_time_sec']:.2f}s, feasible={he['feasible']}) | "
              f"route gap {('%.2f%%' % gap) if gap is not None else 'N/A'} | chosen {chosen['method'] if chosen else '-'}")
        records.append({
            "instance": name, "date": data.get("date", ""), "tier": name.rsplit("_", 1)[1][:-5],
            "policy": policy,
            "exact_status": ex["status"] if ex else "",
            "exact_obj": round(ex["objective_value"], 2) if ex and ex["objective_value"] is not None else "",
            "exact_route_cost": ex_route if ex_route is not None else "",
            "exact_time_sec": round(ex["solve_time_sec"], 4) if ex else "",
            "exact_vehicles": ex["vehicles_used"] if ex else "",
            "heur_obj": round(he["objective_value"], 2),
            "heur_route_cost": he_route,
            "heur_time_sec": round(he["solve_time_sec"], 4),
            "heur_vehicles": he["vehicles_used"],
            "heur_feasible": he["feasible"],
            "shelf_life_penalty": he["cost_breakdown"]["shelf_life_penalty"],
            "route_gap_pct": round(gap, 2) if gap is not None else "",
            "chosen_method": chosen["method"] if chosen else "",
        })
    csv_path = os.path.join(folder, f"benchmark_results_v3_{policy.lower()}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    print(f"Results written to {csv_path}; plans written to {plan_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="IE-2 shelf-life-aware allocation + VRPTW benchmark (v3)")
    ap.add_argument("--folder", default=".")
    ap.add_argument("--policy", default="FEFO", choices=["FEFO", "FIFO"])
    ap.add_argument("--tl-small", type=int, default=20, help="CBC time limit for small/medium (s)")
    ap.add_argument("--tl-full", type=int, default=10, help="CBC time limit for full (s)")
    ap.add_argument("--skip-exact", action="store_true")
    a = ap.parse_args()
    run_full_benchmark(a.folder, a.policy, a.tl_small, a.tl_full, a.skip_exact)
