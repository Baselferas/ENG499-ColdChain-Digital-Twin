# ENG499 Cold Chain Digital Twin — Evaluation Module (IE-3)

**Role:** IE-3 (Evaluation & Project Coordination Lead)  
**Author:** Murat Meriç Kocamaz (`200107011036`)

## Overview
This folder contains the independent ground-truth KPI evaluation pipeline (`evaluate_plan.py`) and the 30-instance benchmark results (`comparison_results.csv`) comparing traditional **Baseline FIFO + Nearest-Neighbour** distribution against **IE-2's RSL-Based VRPTW** plans across all 10 dispatch days and three instance tiers (`small`, `medium`, `full`; 5,868 crates total).

All plans are generated using predicted remaining shelf life (`rsl_predicted_days`) and evaluated strictly against ground-truth shelf life (`rsl_true_days`) from the simulated **ENG499 Cold Chain Dataset**.

## Evaluated KPIs
1. **Store Waste** (crates, rate %, cost at 480 TRY/crate, cabinet-adjusted degradation)
2. **Depot Waste** (unallocated depot crates with `rsl_true_days < 2.0` days)
3. **Crates Delivered Below Minimum RSL** (`rsl_true_days < 2.0` days)
4. **Crates Sold Above Quality Limit** (`delivered_crates - store_waste_crates`)
5. **Total Routing Distance (km) & Transport Cost** (1,500 TRY/vehicle-day + 14 TRY/km)
6. **Time-Window Lateness** (late stops, late minutes, 5 TRY/min penalty)
7. **Total System Cost (TRY)**

## Usage
Place the 30 dataset instance files (`instance_*.json`) in the working directory and point `--plans-dir` to IE-2's exported JSON plans:

```bash
# Evaluate all 30 instances (small, medium, full)
python evaluate_plan.py --tier all --plans-dir ../optimizer/plans --out comparison_results.csv

# Run built-in 6-store verification demo (no external files required)
python evaluate_plan.py --demo
```

## Summary of Results (30 Instances, 5,868 Crates)
- **All 30 Exported Plans:** Total cost reduced by **6.20%** (`152,419.24` → `142,964.24 TRY`, **9,455.00 TRY saved**).
- **Medium Tier (12 stores):** Fleet usage reduced by **38.89%** (`18` → `11` vehicle-days), distance by **39.04%**, and total cost by **38.93%** (**15,080.94 TRY saved**).
- **Full Tier (15–20 stores):** Time-window lateness eliminated by **100%** (`6` late stops / `176.70 min` → `0`).
- **Visualization:** See `sec8_fifo_vs_rsl_chart_real.png` (Report Figure 8.1 & Poster Panel 2).