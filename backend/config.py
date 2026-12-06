"""
Central configuration of the digital-twin backend (CSE-3).

Everything can be overridden with environment variables OR with a `.env` file (repo root or backend/),
so nobody has to edit code.  NEVER commit the .env file (it holds the database password) - see .env.example.

Sensor data
    SENSOR_SOURCE    postgres | csv                     (default: postgres; falls back to csv if the server is unreachable)
    SENSOR_FALLBACK_CSV  1 -> if PostgreSQL fails, continue with the local CSV   (default: 1)
    SENSOR_CSV       path of sensor_readings_clean.csv(.gz)   (default: auto-detect)
    COLDCHAIN_DATA   folder with traceability/, ml/, master/, alerts/, plans/   (default: <repo>/student_data)

PostgreSQL / TimescaleDB (university server)
    PG_HOST PG_PORT PG_DB PG_USER PG_PASSWORD           (password: NO default, set it in .env)
    PG_DSN           optional full SQLAlchemy URL, overrides the five values above
    PG_SCHEMA PG_TABLE PG_TS_COL PG_TEMP_COL            (public / sensor_readings / ts / temperature_c)
    PG_SINCE         optional ISO date, e.g. 2025-06-01 -> read only newer rows (faster start-up)

Live MQTT (CSE-1)
    MQTT_ENABLED=1 MQTT_HOST MQTT_PORT MQTT_USER MQTT_PASSWORD
    MQTT_TOPIC           telemetry   (default coldchain/+/+/telemetry)
    MQTT_ALERT_TOPICS    comma list  (default coldchain/alerts/+)
    MQTT_REPLAY_TOPIC    replay status, retained JSON {state, cycle, sim_time, speed}   (default coldchain/system/replay)
    MQTT_REWIND_MIN      fallback loop detection: telemetry this many minutes behind the live clock = new cycle (default 120)

RSL (CSE-2)        auto-detects rsl_model/week5-6/predict_rsl.py; RSL_PREDICTOR / RSL_MODEL_DIR to override;
                   RSL_SHELF_LIFE_DAYS (fallback baseline only)
Plans (IE-2)       PLANS_DIR  (default <COLDCHAIN_DATA>/plans)
Alerts (CSE-1)     ALERTS_DIR (default <COLDCHAIN_DATA>/alerts), ALERTS_DERIVED, ALERT_MIN_MINUTES,
                   ALERTS_RULE_LEVEL=1 also loads detected_incidents.csv next to incident_events.csv (default 0: merged events only)
Demo               DEMO_CLOCK="2025-06-05T12:00"  default replay time of the depot-stock view
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv() -> None:
    """Tiny .env reader (no extra dependency). Real environment variables win over the file."""
    for p in (REPO_ROOT / ".env", Path(__file__).resolve().parent / ".env"):
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

DATA_DIR = Path(os.environ.get("COLDCHAIN_DATA", REPO_ROOT / "student_data"))
TIMEZONE = "Europe/Istanbul"                       # project time = Turkey local time, UTC+03:00 (no DST)

# ----------------------------- sensor data source ------------------------------------
SENSOR_SOURCE = os.environ.get("SENSOR_SOURCE", "postgres").lower()
SENSOR_FALLBACK_CSV = os.environ.get("SENSOR_FALLBACK_CSV", "1") == "1"
SENSOR_CSV = os.environ.get("SENSOR_CSV", "")

PG_HOST = os.environ.get("PG_HOST", "193.140.102.125")
PG_PORT = int(os.environ.get("PG_PORT", "5432"))
PG_DB = os.environ.get("PG_DB", "TimescaleDB")
PG_USER = os.environ.get("PG_USER", "eng499_ghani")
PG_PASSWORD = os.environ.get("PG_PASSWORD", "CHANGE_ME")      # placeholder -> put the real one in .env
PG_DSN = os.environ.get("PG_DSN", "")
PG_SCHEMA = os.environ.get("PG_SCHEMA", "public")
PG_TABLE = os.environ.get("PG_TABLE", "sensor_readings")
PG_TS_COL = os.environ.get("PG_TS_COL", "ts")                # the DB column is "ts" (not "timestamp")
PG_TEMP_COL = os.environ.get("PG_TEMP_COL", "temperature_c")
PG_SINCE = os.environ.get("PG_SINCE", "")
PG_CONNECT_TIMEOUT = int(os.environ.get("PG_CONNECT_TIMEOUT", "10"))
PG_CHUNK = int(os.environ.get("PG_CHUNK", "500000"))

# ----------------------------- MQTT (agreed format with CSE-1) -----------------------
MQTT_ENABLED = os.environ.get("MQTT_ENABLED", "0") == "1"
MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_USER = os.environ.get("MQTT_USER", "")
MQTT_PASSWORD = os.environ.get("MQTT_PASSWORD", "")
MQTT_TOPIC = os.environ.get("MQTT_TOPIC", "coldchain/+/+/telemetry")
# CSE-1 final interface: alerts on coldchain/alerts/<asset_id>, replay status (retained) on coldchain/system/replay
MQTT_ALERT_TOPICS = [t.strip() for t in os.environ.get("MQTT_ALERT_TOPICS", "coldchain/alerts/+").split(",") if t.strip()]
MQTT_REPLAY_TOPIC = os.environ.get("MQTT_REPLAY_TOPIC", "coldchain/system/replay")
MQTT_REWIND_MIN = int(os.environ.get("MQTT_REWIND_MIN", "120"))   # telemetry older than the live clock by this much = replay loop restarted

# ----------------------------- RSL ---------------------------------------------------
# CSE-2's model is found automatically if <repo>/rsl_model/week5-6/predict_rsl.py exists (needs scikit-learn + joblib)
RSL_PREDICTOR = os.environ.get("RSL_PREDICTOR", "")                  # "module:function" to override
RSL_MODEL_DIR = os.environ.get("RSL_MODEL_DIR", "")                  # folder of predict_rsl.py (optional)
# fallback (kinetic K2-style baseline) calibrated on rsl_training_table.csv:
RSL_SHELF_LIFE_DAYS = float(os.environ.get("RSL_SHELF_LIFE_DAYS", "8.31"))   # kinetic constant C of CSE-2 (8.3084, fitted on all 217 lots)
# equiv_age_at_4c_days = time-temperature integral of CSE-1's RRS (Ratkowsky, DATA_DESCRIPTION.md): RRS(T) = ((T - Tmin)/(Tref - Tmin))^2
RRS_TMIN = -7.8
RRS_TREF = 4.0

# ----------------------------- alerts / plans ----------------------------------------
ALERTS_DIR = Path(os.environ.get("ALERTS_DIR", DATA_DIR / "alerts"))
ALERTS_DERIVED = os.environ.get("ALERTS_DERIVED", "1") == "1"
ALERT_MIN_MINUTES = int(os.environ.get("ALERT_MIN_MINUTES", "30"))
ALERTS_RULE_LEVEL = os.environ.get("ALERTS_RULE_LEVEL", "0") == "1"      # detected_incidents.csv (6,508 rule-level rows) in addition to incident_events.csv
PLANS_DIR = Path(os.environ.get("PLANS_DIR", DATA_DIR / "plans"))

# ----------------------------- business rules ----------------------------------------
WARMUP_END = pd.Timestamp("2025-04-01")   # 25-31 Mar 2025 is the warm-up week -> excluded
FLOOR_WARN_H = 0.5                        # store-floor wait threshold (hours)
MIN_RSL_DELIVERY = 2.0                    # stores reject crates with RSL < 2 days
TEMP_ALERT_C = 8.0                        # assignment: alert when temperature > 8 C
TEMP_SAFE_C = 4.0                         # target storage temperature (reference line)
SPIKE_DELTA = 6.0                         # |reading - rolling median| >= 6 C -> sensor spike
MEDIAN_WINDOW = 5
READING_STEP_MIN = 5                      # one reading every 5 minutes
STALE_MIN = 30                            # last reading older than this -> "stale"
DEPOT_ASSET = "DEPOT_COLDROOM"
DEMO_CLOCK = os.environ.get("DEMO_CLOCK", "")

CHECKPOINT_ORDER = ["arrival"] + [f"display_day_{i}" for i in range(1, 6)]
