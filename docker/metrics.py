"""Metrics computed from saved states only (own code, not the upstream Logger)."""
import json

import numpy as np


def metrics(path):
    """Read a log of run_case.py or an upstream full_logs.npz and return the metrics as a dict."""
    with np.load(path) as f:
        x, ref, dbg = f["CiLX"], f["simREF"], f["simSolverDebug"]
        accel = f["accel"] if "accel" in f.files else f["MPC_SimX"][:, 7]
        meta = json.loads(str(f["meta"])) if "meta" in f.files else {}
    # Lateral deviation: component of (reference - vehicle) along the vehicle's left axis
    dx, dy = ref[:, 0] - x[1:, 0], ref[:, 1] - x[1:, 1]
    lat = np.abs(-np.sin(x[1:, 2]) * dx + np.cos(x[1:, 2]) * dy)
    vel = np.abs(x[1:, 3] - ref[:, 3])
    # Limits of Config/EDGAR/ggv.csv; braking limit 3.5 m/s2 as in the upstream controller
    ax_max = np.where(accel >= 0, np.interp(x[:, 3], [0, 11.11, 12, 37.5], [3, 3, 2.5, 2.5]), 3.5)
    comb = np.hypot(accel / ax_max, x[:, 3] * x[:, 5] / 5.886)
    failed = dbg[:, 4] != 0
    t_ms = 1e3 * dbg[:, 1]
    return {
        "lat_max": lat.max(), "lat_mean": lat.mean(), "lat_p25": np.percentile(lat, 25),
        "lat_median": np.median(lat), "lat_p75": np.percentile(lat, 75), "vel_max": vel.max(),
        "vel_rmse": np.sqrt(np.mean(vel ** 2)), "comb_max": comb.max(), "comb_over_1": np.mean(comb > 1.0),
        "comb_over_105": np.mean(comb > 1.05), "failed": int(failed.sum()),
        "first_failed": int(np.argmax(failed)) if failed.any() else -1, "steps": len(ref),
        "complete": bool(np.isfinite(x).all() and len(ref) == meta.get("steps_planned", len(ref))),
        "vehicle": meta.get("vehicle", "repository"),
        "t_mean": t_ms.mean(), "t_max": t_ms.max(), "lat": lat,
    }
