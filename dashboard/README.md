# dashboard/ – Digital Twin dashboard (CSE-3)

* `dashboard_v2.py` – final dashboard (Streamlit), talks to the backend API
* `app.py` – Week 2 screen (reads the data files directly, kept for the record)

## Run
```bash
python -m uvicorn backend.main:app --port 8000        # terminal 1 (repository root)
python -m streamlit run dashboard/dashboard_v2.py     # terminal 2  ->  http://localhost:8501
```
One click on Windows: `baslat.bat` (backend → waits for `/health` → demo publisher → dashboard). Different API address: `COLDCHAIN_API=http://host:8000`.

## Pages
* **📋 Overview** – shipment-unit list with alert flags, counts, alerts per store
* **🔎 Shipment unit** – replay slider, current location / temperature / RSL / alerts, journey, temperature history, RSL checkpoints
* **🏭 Depot stock** – lots in the depot cold room: crates, label days left, RSL (P10–P90), hours above 8 °C; replay time or live MQTT clock
* **🚨 Alerts** – CSE-1 incidents (live MQTT + `incident_events.csv`). Status: **🔔 ACTIVE** (`open`, highlighted, listed above the timeline) ·
  **✔ closed** · **↪ superseded** (hidden by default, separate counter, "Show superseded" checkbox). Filters: type, status, source, asset, only active.
* **🚚 Distribution plan** – IE-2 plan (30 plans: 10 days × small / medium / full): routes, lot → store table with RSL at delivery, planned arrival, RSL < 2 d check
* **📡 Live stream** – MQTT status, **replay status** (state, cycle, speed, simulated time, loop), live temperature chart per asset, latest reading per sensor,
  live alerts (🔔 ACTIVE), depot RSL updating every 5 s. When CSE-1's replay starts a new cycle the page starts clean (a toast says so).

Data is simulated (dataset report). Screenshots for the user guide: see the report appendix.
