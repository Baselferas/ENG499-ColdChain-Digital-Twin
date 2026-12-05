# backend/ – Digital Twin API (CSE-3) · final version

REST API of the digital twin: shipment-unit state, temperature history, RSL, depot stock, CSE-1 alerts
(`open` / `closed` / `superseded`), IE-2 distribution plans and the live MQTT feed with CSE-1's replay status.
All data is **simulated** (see the dataset report).

## Run (from the repository root)
```bash
pip install -r backend/requirements.txt
copy .env.example .env          # Windows (Linux/macOS: cp)  -> put PG_PASSWORD into .env   (never commit .env)
python -m backend.check_setup   # pre-flight: DB, CSV, MQTT, plan/alert folders
python -m uvicorn backend.main:app --port 8000
python -m backend.test_interface   # offline test of the CSE-1 interface (no broker, no database)
```
Docs: http://127.0.0.1:8000/docs · `prepare_sensor_data.py` must stay in this folder.

## Sensor data: PostgreSQL/TimescaleDB with CSV fallback
| Setting | Meaning |
|---|---|
| `SENSOR_SOURCE=postgres` (default) | university TimescaleDB, table `public.sensor_readings` (campus network) |
| `SENSOR_SOURCE=csv` | local `sensor_readings_clean.csv(.gz)` |
| `SENSOR_FALLBACK_CSV=1` (default) | PostgreSQL unreachable / no password / error → automatic switch to the CSV; `/health` shows `sensor_source` and `fallback_reason` |

DB columns used: `ts → timestamp`, `temperature_c`, `asset_id`, `sensor_id`, `on_board`. All timestamps are converted to
**Europe/Istanbul (+03:00)** and returned without offset. The same data rules are applied for both sources: vehicle readings only
while `on_board = true`, empty temperature dropped (a `gap` row means *unknown*, not *normal*), isolated spikes replaced by a rolling
median, TS-U07 warm drift corrected. `PG_SINCE=2025-06-01` reads less data for a faster start.

## Endpoints
| Path | Purpose |
|---|---|
| `GET /health` | status, data source, row counts, MQTT status incl. **replay** (state, cycle, resets), alert counts |
| `GET /clock` | replay range, live MQTT clock, default time, **replay** (state, cycle, sim_time, speed, loop) |
| `GET /live/replay` | CSE-1 replay status only |
| `GET /shipment-units`, `/{su}/state`, `/journey`, `/temperature`, `/rsl` | shipment units: state at a time, journey, temperature, RSL checkpoints |
| `GET /depot/stock?as_of=` | lots in the depot cold room: crates, label days left, RSL (+P10–P90), status |
| `GET /alerts?types=&asset=&source=&since=&until=&limit=&status=&include_superseded=` | merged CSE-1 alerts; default = `open` + `closed` |
| `GET /alerts/summary` · `POST /alerts` | counts (superseded separate) · inject one alert (demo/tests) |
| `GET /plans` · `GET /plans/{plan_id}` | IE-2 plan files · plan with route summary and RSL checks |
| `GET /sensors/latest` · `GET /sensors/series?asset=&hours=` | newest reading per sensor · live buffer of one asset (cleared at every replay cycle) |
| `GET /stores` | store list |

## Interfaces
**CSE-1 (iot/)** – start order: broker → `python incident_detector.py --live` → `python replay_mqtt.py --day-per-min 1 --loop`
(the detector has no history, start it before the replay). Demo day: `--start 2025-07-15 --end 2025-07-16 --loop`.
* Telemetry `coldchain/<asset_id>/<sensor_id>/telemetry`, QoS 1 (format unchanged).
* **Replay status** `coldchain/system/replay` (retained JSON `state, cycle, sim_time, speed, loop`). When `cycle` changes the twin clears
  its live buffer (`SERIES`, `LATEST`), the live clock and the live alerts. Fallback: telemetry more than `MQTT_REWIND_MIN` minutes behind the
  live clock also counts as a new cycle; the two triggers never reset twice for one cycle change.
* **Alerts** `coldchain/alerts/+`, field `status`: `open` = active early warning · `closed` = final start/end/duration/peak (updates the open
  alert) · `superseded` = replaced by a more severe alert (kept, hidden by default, **not counted**). `door_left_open` arrives once as `closed`.
  Cold room `sensor_id` = `TS-CR-1+TS-CR-2`.
* **Matching** `asset_id + incident_type + start_timestamp` (never `alert_id`: it restarts with the detector). Strength order
  `superseded > closed > open`: a late `open` never re-opens a closed alert.
* **History** `incident_events.csv` (5,268 merged events: `event_id, asset_id, sensor_id, primary_type, all_types, start, end, duration_min,
  peak_temp_c, rules_fired, severity`) → copy to `student_data/alerts/`. If `detected_incidents.csv` (6,508 rule-level rows) is also there it is
  ignored, otherwise every incident would be counted twice (`ALERTS_RULE_LEVEL=1` loads both). Repeated sensor ids in the merged file
  (`TS-CR-1+TS-CR-1+TS-CR-2+TS-CR-2`) are de-duplicated. A live alert replaces the file incident with the same key or an overlapping one of the same type and asset.

**CSE-2 (rsl_model/)** – `rsl_model/week5-6/predict_rsl.py` (`ML_Gradient_Boosting_M2`, P10–P90 band) is detected automatically (needs `scikit-learn`,
`joblib`; keep `rsl_gb_artifact.joblib` next to it). SU checkpoints use the training-table rows; depot lots use the exposure computed by the twin
(Q10 equivalent age at 4 °C). Fallback: kinetic baseline (`source` says which). Override: `RSL_PREDICTOR=module:function`, `RSL_MODEL_DIR=<folder>`.

**IE-2 (optimizer/)** – native export `optimizer/plans/plan_instance_<date>_<small|medium|full>.json` (30 files) → copy to `student_data/plans/`.
The twin shows method, status, objective, solve time, routes with planned arrivals and the lot → store allocation, and flags lots with RSL < 2 d.
Columns the export does not contain (distance, departure, time window, lateness) are not shown.

## Files
`main.py` API · `twin_service.py` state, depot stock · `alerts.py` · `plans.py` · `rsl.py` · `mqtt_live.py` · `data_store.py` (PostgreSQL/CSV) ·
`config.py` · `prepare_sensor_data.py` · `check_setup.py` · `make_sample_plan.py` · `demo_publisher.py` (backup stream when CSE-1's replay is not running) ·
`test_interface.py` (offline interface test)
