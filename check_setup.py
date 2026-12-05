"""
Pre-flight check (run this first, also tomorrow morning before the demo):
    python -m backend.check_setup
Tests: .env/password, PostgreSQL connection + table columns + time range, local CSV, MQTT broker, plans/alerts folders.
"""
from __future__ import annotations

import socket

from . import config as cfg


def line(ok, msg):
    print(("  [OK]   " if ok else "  [FAIL] ") + msg)


def main():
    print(f"\nConfig: source={cfg.SENSOR_SOURCE} fallback_csv={cfg.SENSOR_FALLBACK_CSV} data={cfg.DATA_DIR}")
    print(f"        db={cfg.PG_USER}@{cfg.PG_HOST}:{cfg.PG_PORT}/{cfg.PG_DB}  table={cfg.PG_SCHEMA}.{cfg.PG_TABLE}  ts col='{cfg.PG_TS_COL}'")
    print("\n1) PostgreSQL / TimescaleDB")
    line(cfg.PG_PASSWORD not in ("", "CHANGE_ME") or bool(cfg.PG_DSN), "PG_PASSWORD is set (not the placeholder)")
    try:
        with socket.create_connection((cfg.PG_HOST, cfg.PG_PORT), timeout=5):
            line(True, f"TCP {cfg.PG_HOST}:{cfg.PG_PORT} reachable")
    except OSError as exc:
        line(False, f"TCP {cfg.PG_HOST}:{cfg.PG_PORT} not reachable ({exc}) -> campus network/VPN? The CSV fallback will be used.")
    try:
        from sqlalchemy import text

        from .data_store import pg_engine
        eng = pg_engine()
        with eng.connect() as c:
            line(True, "login OK, server time zone: " + str(c.execute(text("show timezone")).scalar()))
            cols = c.execute(text("select column_name, data_type from information_schema.columns "
                                  "where table_name=:t order by ordinal_position"), {"t": cfg.PG_TABLE}).all()
            line(bool(cols), "columns: " + ", ".join(f"{a}({b})" for a, b in cols))
            ts = cfg.PG_TS_COL
            n, a, b = c.execute(text(f'select count(*), min("{ts}"), max("{ts}") from {cfg.PG_SCHEMA}.{cfg.PG_TABLE}')).one()
            line(n > 0, f"{n:,} rows, {a} .. {b}")
            ids = [r[0] for r in c.execute(text(f"select distinct asset_id from {cfg.PG_SCHEMA}.{cfg.PG_TABLE} order by 1")).all()]
            line(bool(ids), f"{len(ids)} assets: {', '.join(map(str, ids[:30]))}")
            tabs = [r[0] for r in c.execute(text("select table_name from information_schema.tables where table_schema='public'")).all()]
            print("         other tables in public:", ", ".join(tabs))
    except Exception as exc:  # noqa: BLE001
        line(False, f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}")

    print("\n2) Local CSV (fallback)")
    try:
        from .data_store import _find_sensor_csv
        line(True, f"found {_find_sensor_csv()}")
    except Exception as exc:  # noqa: BLE001
        line(False, str(exc))

    print("\n3) MQTT broker")
    try:
        with socket.create_connection((cfg.MQTT_HOST, cfg.MQTT_PORT), timeout=3):
            line(True, f"{cfg.MQTT_HOST}:{cfg.MQTT_PORT} reachable (MQTT_ENABLED={int(cfg.MQTT_ENABLED)})")
    except OSError as exc:
        line(False, f"{cfg.MQTT_HOST}:{cfg.MQTT_PORT} not reachable ({exc}) - ask CSE-1 for host/port or start Mosquitto")
    print("   alert topics:", cfg.MQTT_ALERT_TOPICS)

    print("\n4) Files from CSE-1 / IE-2")
    for name, d in (("alerts (CSE-1)", cfg.ALERTS_DIR), ("plans (IE-2)", cfg.PLANS_DIR)):
        files = [p.name for p in d.glob("*")] if d.exists() else []
        line(bool(files), f"{name}: {d} -> {files or 'empty (python -m backend.make_sample_plan creates a sample plan)'}")
    print()


if __name__ == "__main__":
    main()
