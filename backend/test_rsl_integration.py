"""
Offline test of the CSE-2 RSL interface (final model):

    python -m backend.test_rsl_integration

Checks: final model found and loaded, CSE-1's RRS definition, outputs (P10-P90, risk tiers, short aliases),
safe fallbacks (missing artifact, invalid input) and one live depot-stock call.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg
from . import rsl
from . import twin_service as svc


def check(cond, text):
    print(("PASS " if cond else "FAIL ") + text)
    if not cond:
        raise SystemExit(1)


def feat(eq, **kw):
    f = {"lot_id": "LTEST", "elapsed_days": 2.0, "equiv_age_at_4c_days": eq, "mean_temp_c": 4.2, "max_temp_c": 5.0,
         "meas_dh_above_4": 1.0, "meas_dh_above_8": 0.0, "missing_hours": 0.0}
    f.update(kw)
    return f


def main():
    st = rsl.status()
    check(st["loaded"] and st["predictor"] == "rsl_model.predict_rsl:predict_rsl",
          f"final CSE-2 model loaded via 'from rsl_model.predict_rsl import predict_rsl' ({st['predictor']})")

    # CSE-1's RRS (DATA_DESCRIPTION.md: 10 C ~ 2.3x, 20 C ~ 5.5x faster than 4 C)
    r = svc.rrs([4.0, 10.0, 20.0])
    check(abs(r[0] - 1) < 1e-9 and abs(r[1] - 2.28) < 0.02 and abs(r[2] - 5.55) < 0.05, f"RRS(4/10/20 C) = {np.round(r, 2).tolist()} (Ratkowsky, Tmin -7.8 C)")
    lf = svc.lot_features("L1", pd.Timestamp("2025-07-15 00:00"), pd.Timestamp("2025-07-15 12:00"), pd.NaT,
                          pd.Series([4.0] * 144, index=pd.date_range("2025-07-15", periods=144, freq="5min")))
    check(abs(lf["equiv_age_at_4c_days"] - 0.5) < 1e-6, "12 h at 4 C = 0.5 d equivalent age")

    # model output
    out = rsl.predict_lots([feat(0.5), feat(3.0), feat(5.0), feat(7.0), feat(9.0)])
    p = [o["predicted_days"] for o in out]
    check(all(o["lower_days"] <= o["predicted_days"] <= o["upper_days"] for o in out), "P10 <= RSL <= P90 for every lot")
    check(p == sorted(p, reverse=True), f"RSL falls as the equivalent age grows: {np.round(p, 2).tolist()}")
    check([o["risk_status"] for o in out][0] == "SAFE" and [o["risk_status"] for o in out][-1] == "CRITICAL", "risk tiers SAFE ... CRITICAL")
    for o in out:
        exp = "CRITICAL" if o["lower_days"] <= 1.0 else ("WARNING" if o["lower_days"] <= 3.0 else "SAFE")
        check(o["risk_status"] == exp, f"risk_status {o['risk_status']} matches the agreed P10 rule (CRITICAL<=1 d, WARNING<=3 d) at P10={o['lower_days']:.2f}")
        break
    from rsl_model import predict_rsl as pr
    raw = pr.predict_rsl({"equiv_age_at_4c_days": 3.0})
    check(raw["predicted_rsl"] == raw["rsl_pred_days"] and raw["lower_bound"] == raw["rsl_lower_p10_days"] and raw["upper_bound"] == raw["rsl_upper_p90_days"],
          "short aliases predicted_rsl / lower_bound / upper_bound = long names")
    check((pr.CRITICAL_DAYS, pr.WARNING_DAYS) == (1.0, 3.0), "tier constants 1 d / 3 d (agreed with CSE-2)")

    # fallbacks
    fb = pr.predict_rsl({"equiv_age_at_4c_days": 3.0}, artifact_path="/does/not/exist.joblib")
    check(fb["method"] == "kinetic_fallback", "missing artifact -> CSE-2's own kinetic fallback")
    bad = rsl.predict_lots([feat(float("nan"))])
    check(bad[0]["predicted_days"] is not None and "kinetic baseline" in bad[0]["source"], "invalid input (NaN) -> twin baseline, no crash")

    # live depot stock
    from .data_store import DataStore
    d = svc.depot_stock(DataStore.load(), pd.Timestamp("2025-06-05T12:00"))
    check(d["lots"] and all(l["risk_status"] in ("SAFE", "WARNING", "CRITICAL") for l in d["lots"]) and "risk_critical" in d["totals"],
          f"depot stock: {len(d['lots'])} lots with risk_status from the final model")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
