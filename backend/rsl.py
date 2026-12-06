"""
RSL hook (interface CSE-2 <-> CSE-3).

CSE-2's FINAL model (rsl_model/predict_rsl.py: kinetic-anchored hybrid + conformal P10-P90 interval, rsl_final_artifact.joblib)
is plugged in as   from rsl_model.predict_rsl import predict_rsl, predict_rsl_batch :
  * found automatically if <repo>/rsl_model/predict_rsl.py exists; the older week5-6 model is only the second choice.
    Override: RSL_MODEL_DIR=<folder of predict_rsl.py>   or   RSL_PREDICTOR=module:function  (<function>_batch is used when it exists)
  * needs  scikit-learn + joblib  (backend/requirements.txt). If anything fails the twin falls back (never crashes):
      level 1 (SU checkpoint) -> reference RSL of rsl_training_table.csv (target_rsl_days)
      level 2 (lot, live)     -> kinetic K2-style baseline:  RSL = RSL_SHELF_LIFE_DAYS - equiv_age_at_4c_days

CSE-2 output  {rsl_pred_days, rsl_lower_p10_days, rsl_upper_p90_days, risk_status, model_version, ...}
(risk_status on the P10 lower bound, agreed with CSE-2: CRITICAL <= 1 d, WARNING <= 3 d, else SAFE; short aliases
 predicted_rsl / lower_bound / upper_bound are also delivered)
is converted to the twin format  {predicted_days, uncertainty_days (= half of P10..P90), lower_days, upper_days}.

Two levels:
 1. SU checkpoint level  checkpoint_to_rsl / rsl_series / rsl_at   (record = one row of rsl_training_table.csv)
 2. LOT level, live      predict_lots(features)  - depot lots; the twin computes the exposure since production from the
                         newest readings (database + live MQTT) and maps it to CSE-2's feature columns.
Note: equiv_age_at_4c_days of a depot lot is computed by the twin from the live temperatures with CSE-1's own formula
(Ratkowsky RRS, Tmin -7.8 C, Tref 4 C, twin_service.rrs); gaps count as 4 C. The depot lot is passed as checkpoint "arrival" and
without route / display exposure, so live lot RSL is an estimate.
"""
from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

import pandas as pd

from . import config as cfg

log = logging.getLogger("twin.rsl")

_predictor = None
_batch = None
_spec = ""
_warned = False


def _find_spec() -> str:
    if cfg.RSL_PREDICTOR:
        return cfg.RSL_PREDICTOR
    if cfg.RSL_MODEL_DIR and (Path(cfg.RSL_MODEL_DIR) / "predict_rsl.py").exists():
        sys.path.insert(0, str(Path(cfg.RSL_MODEL_DIR)))
        return "predict_rsl:predict_rsl"
    if (cfg.REPO_ROOT / "rsl_model" / "predict_rsl.py").exists():           # final model (CSE-2): package import, as CSE-2 documents
        if str(cfg.REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(cfg.REPO_ROOT))
        return "rsl_model.predict_rsl:predict_rsl"
    d = cfg.REPO_ROOT / "rsl_model" / "week5-6"                              # older model (fallback)
    if (d / "predict_rsl.py").exists():
        sys.path.insert(0, str(d))
        return "predict_rsl:predict_rsl"
    return ""


def _load() -> None:
    global _predictor, _batch, _spec
    _spec = _find_spec()
    if not _spec:
        log.info("No CSE-2 model found - using the reference RSL / kinetic baseline.")
        return
    try:
        mod_name, fn_name = _spec.split(":")
        mod = importlib.import_module(mod_name)
        _predictor = getattr(mod, fn_name)
        _batch = getattr(mod, fn_name + "_batch", None)
        log.info("Using CSE-2 RSL predictor %s (batch: %s)", _spec, _batch is not None)
    except Exception as exc:  # noqa: BLE001 - never crash the backend because of the model
        _predictor = _batch = None
        log.warning("Could not load RSL predictor '%s' (%s). Falling back.", _spec, exc)


_load()


def status() -> dict:
    return {"predictor": _spec or None, "loaded": _predictor is not None, "batch": _batch is not None}


def _num(v):
    return None if v is None or pd.isna(v) else float(v)


def _norm(out: dict) -> dict:
    """CSE-2 output (or the twin's own) -> twin format."""
    pred = out.get("predicted_days", out.get("rsl_pred_days"))
    lo = out.get("lower_days", out.get("rsl_lower_p10_days"))
    hi = out.get("upper_days", out.get("rsl_upper_p90_days"))
    unc = out.get("uncertainty_days")
    if unc is None and lo is not None and hi is not None:
        unc = (float(hi) - float(lo)) / 2
    return {"predicted_days": _num(pred), "uncertainty_days": _num(unc), "lower_days": _num(lo), "upper_days": _num(hi),
            "risk_status": out.get("risk_status"), "model_version": out.get("model_version")}


def _external(records: list[dict]) -> list[dict]:
    """Run CSE-2's function on a list of feature dicts (batch if available). Raises on failure."""
    if _batch is not None:
        outs = _batch(records)
    else:
        outs = [_predictor(r) for r in records]
    return [_norm(o) for o in outs]


# --------------------------------------------------------------------------------------
# level 1: SU checkpoints
# --------------------------------------------------------------------------------------
def _checkpoint_dict(row: pd.Series, res: dict | None) -> dict:
    ref = _num(row.get("target_rsl_days"))
    if res is not None:
        pred, unc, source = res["predicted_days"], res["uncertainty_days"], f"RSL model (CSE-2) · {res.get('model_version') or ''}".strip(" ·")
    else:
        pred, unc, source = ref, None, "rsl_training_table (reference RSL)"
    return {
        "su_id": row.get("su_id"), "lot_id": row.get("lot_id"), "checkpoint": row.get("checkpoint"),
        "checkpoint_time": row.get("checkpoint_time"),
        "predicted_days": pred, "uncertainty_days": unc,
        "lower_days": None if res is None else res["lower_days"], "upper_days": None if res is None else res["upper_days"],
        "risk_status": None if res is None else res.get("risk_status"),
        "reference_days": ref,
        "label_days_left": _num(row.get("label_days_left")),
        "equiv_age_at_4c_days": _num(row.get("equiv_age_at_4c_days")),
        "source": source,
    }


def checkpoint_to_rsl(row: pd.Series) -> dict:
    res = None
    if _predictor is not None:
        try:
            res = _external([row.to_dict()])[0]
        except Exception as exc:  # noqa: BLE001
            log.warning("RSL predictor failed for %s (%s) - using the reference RSL", row.get("su_id"), exc)
    return _checkpoint_dict(row, res)


def rsl_series(ml_su: pd.DataFrame) -> list[dict]:
    """All checkpoints of one SU in time order (one batch call to the model)."""
    rows = [r for _, r in ml_su.iterrows()]
    results: list = [None] * len(rows)
    if _predictor is not None and rows:
        try:
            results = _external([r.to_dict() for r in rows])
        except Exception as exc:  # noqa: BLE001
            log.warning("RSL predictor failed (%s) - using the reference RSL", exc)
    return [_checkpoint_dict(r, res) for r, res in zip(rows, results)]


def rsl_at(ml_su: pd.DataFrame, as_of) -> dict | None:
    """RSL of the last checkpoint that already happened at `as_of` (None before arrival)."""
    done = ml_su[ml_su["checkpoint_time"] <= pd.Timestamp(as_of)]
    if done.empty:
        return None
    return checkpoint_to_rsl(done.iloc[-1])


# --------------------------------------------------------------------------------------
# level 2: lots, live
# --------------------------------------------------------------------------------------
def _lot_record(f: dict) -> dict:
    """Twin lot features -> CSE-2's feature columns (a lot in the depot cold room)."""
    age_h = f["elapsed_days"] * 24
    return {
        "su_id": None, "lot_id": f["lot_id"], "checkpoint": "arrival", "store": None,
        "equiv_age_at_4c_days": f["equiv_age_at_4c_days"], "age_h": age_h, "hours_coldroom": age_h,
        "hours_dock": 0.0, "hours_vehicle": 0.0, "hours_vehicle_stop": 0.0, "hours_floor": 0.0, "hours_display": 0.0,
        "meas_mean_c": f["mean_temp_c"], "meas_max_c": f["max_temp_c"],
        "meas_dh_above_4": f["meas_dh_above_4"], "meas_dh_above_8": f["meas_dh_above_8"],
        "meas_missing_h": f["missing_hours"], "hours_without_sensor": f["missing_hours"],
        "ambient_max_c_on_route": None,          # final model: only equiv_age, checkpoint, meas_mean_c, meas_dh_above_8, hours_display, ambient are used
    }


def _baseline(f: dict) -> dict:
    return {"predicted_days": max(0.0, cfg.RSL_SHELF_LIFE_DAYS - f["equiv_age_at_4c_days"]), "uncertainty_days": None,
            "lower_days": None, "upper_days": None, "risk_status": None,
            "source": f"kinetic baseline ({cfg.RSL_SHELF_LIFE_DAYS:g} d - equiv. age)"}


def predict_lots(features: list[dict]) -> list[dict]:
    """RSL (+ uncertainty) for a list of lot feature dicts (see twin_service.lot_features)."""
    global _warned
    if not features:
        return []
    if _predictor is not None:
        try:
            outs = _external([_lot_record(f) for f in features])
            return [{**o, "source": f"RSL model (CSE-2) · {o.get('model_version') or ''}".strip(" ·")} for o in outs]
        except Exception as exc:  # noqa: BLE001
            if not _warned:
                log.warning("RSL predictor failed on lot features (%s) - using the kinetic baseline", exc)
                _warned = True
    return [_baseline(f) for f in features]
