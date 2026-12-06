# GAZIANTEP UNIVERSITY
## Faculty of Engineering
### ENG499 Multidisciplinary Engineering Capstone Project (2026–2027 Fall)

**Project Title:** IoT-Based Digital Twin for Remaining Shelf-Life Prediction and Distribution Planning Optimization in the Cold Chain  
**Supervisor:** Assoc. Prof. Dr. Bülent Haznedar (Department of Computer Engineering)  
**Team:** 3 Computer Engineering (CSE) + 3 Industrial Engineering (IE) students

> **All data in this repository is simulated** (pasteurised-milk cold chain of Gaziantep: 1 depot cold room, 3 refrigerated vehicles, 20 stores,
> 25 sensors on 23 assets, April–September 2025, 5-minute steps). See the dataset report for the generation method and sources.

---

## 1. Project description
Conventional distribution planning relies on static expiry dates and FIFO. This project builds an end-to-end **digital twin** that links
real-time cold-chain monitoring with distribution planning based on the *predicted remaining shelf life* (RSL):

`CSE-1 MQTT / TimescaleDB → FastAPI backend → CSE-2 RSL model + IE-2 optimizer plans → Streamlit dashboard`

* **IoT simulation and incident detection (CSE-1):** MQTT telemetry, rule-based incident alerts (`open` / `closed` / `superseded`), sensor-fault list.
* **RSL prediction (CSE-2):** kinetic baseline and Gradient Boosting model with P10–P90 band (holdout MAE 0.85 d, RMSE 1.12 d).
* **Distribution optimization (IE-2):** shelf-life-aware allocation and VRPTW (exact model on small instances, heuristic on larger ones).
* **Digital twin and integration (CSE-3):** backend API, depot stock with live RSL, alerts, plan viewer, live stream page, one-click start.
* **Evaluation (IE-3):** FIFO vs RSL-based planning on 10 instance days.

## 2. Main results (10 days, 806 crates, 4 scenarios: normal, 43.1 °C heat wave, refrigeration/sensor faults, high demand)
| KPI | FIFO | RSL-based | Change |
|---|---|---|---|
| Total system cost | 43,886 TRY | 29,882 TRY | **−31.9 %** |
| Store waste | 40.0 crates (4.96 %) | 14.5 crates (1.80 %) | −63.8 % |
| Crates delivered below the minimum RSL (< 2.0 d) | 31 (3.85 %) | 4 (0.50 %) | −87.1 % |
| Crates sold above the quality limit | 766.0 (95.0 %) | 791.5 (98.2 %) | +3.3 % |
| Routing distance | 634.0 km | 565.9 km | −10.7 % |
| Lateness | 162 min (810 TRY) | 0 min (0 TRY) | −100 % |

## 3. Quick start (dashboard)
```bash
pip install -r backend/requirements.txt
copy .env.example .env                       # fill PG_PASSWORD, or set SENSOR_SOURCE=csv (works outside the campus network)
python -m uvicorn backend.main:app --port 8000
python -m streamlit run dashboard/dashboard_v2.py
```
Windows: double-click `baslat.bat`. Live demo with CSE-1's stream: broker → `python incident_detector.py --live` →
`python replay_mqtt.py --start 2025-07-15 --end 2025-07-16 --day-per-min 1 --loop`, backend with `MQTT_ENABLED=1`
(details: `backend/README.md`, `iot/LAST_WEEK/cse1_iot/README.md`).

**Never commit** `.env` or `student_data/` (database password, course data).

## 4. Repository structure
* `iot/` : MQTT simulator/replay, incident detector, loader, results (`incident_events.csv`, `sensor_faults.csv`) – CSE-1
* `rsl_model/` : kinetic and ML RSL models, `week5-6/predict_rsl.py` – CSE-2
* `optimizer/` : MILP/heuristic solvers, `plans/` (30 JSON plans) – IE-2
* `backend/` : FastAPI digital-twin API, alert/plan/RSL/MQTT modules – CSE-3
* `dashboard/` : Streamlit dashboard – CSE-3
* `evaluate_plan.py`, `first_comparison_table.csv` : KPI evaluation – IE-3
* `data/`, `docs/` : data notes, reports, minutes

## 5. Team and work packages
| Work package | Role | Student |
| :--- | :--- | :--- |
| **CSE-1** | IoT Simulation & Data Lead | AbdulGhani Sawas |
| **CSE-2** | RSL Modeling Lead | Abdullah Alahmad |
| **CSE-3** | Digital Twin & Integration Lead | Basil Elcabiri |
| **IE-1** | Cold Chain Process & Data Lead | Ömer Kabacık |
| **IE-2** | Optimization Modeling Lead | Ahmet Yasin Kaya |
| **IE-3** | Evaluation & Coordination Lead | Murat Meriç Kocamaz |
