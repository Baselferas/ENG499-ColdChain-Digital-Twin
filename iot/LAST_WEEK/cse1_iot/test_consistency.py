"""Check that LIVE mode (streaming engine) finds exactly the same incidents as BATCH mode.
Usage: python test_consistency.py [--file output_clean/sensor_readings_clean.csv.gz]
No MQTT broker needed: the cleaned file is fed to the streaming engine in replay order."""
import argparse, sys
import pandas as pd
import message_format as mf
import incident_detector as idet

ap = argparse.ArgumentParser()
ap.add_argument("--file", default=mf.CLEAN_FILE)
args = ap.parse_args()

df = mf.read_clean(args.file)
batch = idet.detect_all_batch(df)

events = []
eng = idet.StreamEngine(events.append)
p = mf.prepare(df)
for r in p.itertuples(index=False):
    eng.process(mf.row_to_message(r))
eng.finish()

closed = [e for e in events if e["event"] == "close"]
key = lambda a, s, t, st, en, d, pk, sev: (a, s, t, st, en, int(d), round(float(pk), 2), sev)
B = sorted(key(r.asset_id, r.sensor_id, r.type, r.start, r.end, r.duration_min, r.peak_temp_c, r.severity)
           for r in batch.itertuples(index=False))
L = sorted(key(e["asset_id"], e["sensor_id"], e["type"], e["start"], e["end"], e["duration_min"],
               e["peak_temp_c"], e["severity"]) for e in closed)
print("batch incidents: %d | live closed alerts: %d | live open alerts: %d" % (
    len(B), len(L), sum(e["event"] == "open" for e in events)))
only_b = [x for x in B if x not in set(L)]
only_l = [x for x in L if x not in set(B)]
print("only in batch: %d | only in live: %d" % (len(only_b), len(only_l)))
for x in only_b[:10]: print("  batch only:", x)
for x in only_l[:10]: print("  live only :", x)
sys.exit(0 if not only_b and not only_l and len(B) == len(L) else 1)
