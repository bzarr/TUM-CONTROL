#!/usr/bin/env python3
"""Identify the vehicle and tyre parameters behind the published ACC 2024 logs.

Every logged step is repeated with the equations of Vehicle_Simulator/sim_model_dynamic_stm_pacejka.py (same
integrator: 4 Runge-Kutta steps of 5 ms) from the logged state and inputs. The parameters are first those of
Config/EDGAR and then a least-squares fit to one log. The other logs are not used in the fit.
"""
import numpy as np
import yaml
from list_cases import LOGS
from scipy.optimize import least_squares

FIT_LOG = "NMPC_FnodistSE_n10uph15v0.8vlt0.35yrt0.035p0.82023-09-17_16-06-27"
NAMES = ["lf", "lr", "Iz", "Bf", "Cf", "Df", "Ef", "Br", "Cr", "Dr", "Er"]
G = 9.81


def repository_parameters():
    config = LOGS.parents[1] / "Config" / "EDGAR"
    veh = yaml.safe_load((config / "veh_params_sim.yaml").read_text())
    tyre = yaml.safe_load((config / "pacejka_params.yaml").read_text())["tire_params"]
    return {**{k: float(veh[k]) for k in ("lf", "lr", "m", "Iz", "S", "Cd", "ro")}, **tyre["front"], **tyre["rear"]}


def magic(b, c, d, e, slip):
    return d * np.sin(c * np.arctan(b * slip - e * (b * slip - np.arctan(b * slip))))


def derivative(x, acc, steer_rate, p):
    yaw, vx, vy, rate, delta = x[:, 2:].T
    v = np.hypot(vx, vy) * 3.6 / 100
    roll = 0.009 + 0.002 * v + 0.0003 * v ** 4
    fz_f, fz_r = (p["m"] * G * p[k] / (p["lf"] + p["lr"]) for k in ("lr", "lf"))
    fx_f, fx_r = -roll * fz_f, p["m"] * acc - roll * fz_r
    slip_f = delta - np.arctan((vy + p["lf"] * rate) / vx)
    slip_r = np.arctan((p["lr"] * rate - vy) / vx)
    use_f = np.clip(fx_f / (fz_f * np.hypot(1, p["Cf"])), -0.98, 0.98)
    use_r = np.clip(fx_r / (fz_r * np.hypot(1, p["Cr"])), -0.98, 0.98)
    fy_f = magic(p["Bf"], p["Cf"], p["Df"], p["Ef"], slip_f) * np.sqrt(1 - use_f ** 2)
    fy_r = magic(p["Br"], p["Cr"], p["Dr"], p["Er"], slip_r) * np.sqrt(1 - use_r ** 2)
    drag = 0.5 * p["ro"] * p["S"] * p["Cd"] * vx ** 2
    side = fy_f * np.cos(delta) + fx_f * np.sin(delta)
    return np.stack([
        vx * np.cos(yaw) - vy * np.sin(yaw), vx * np.sin(yaw) + vy * np.cos(yaw), rate,
        (fx_r - drag - fy_f * np.sin(delta) + fx_f * np.cos(delta)) / p["m"] + vy * rate,
        (fy_r + side) / p["m"] - vx * rate, (p["lf"] * side - p["lr"] * fy_r) / p["Iz"], steer_rate], axis=1)


def one_step_error(log, p, h=0.005):
    """Error of the next v_lon, v_lat and yaw rate for every logged step, (n, 3)."""
    x = log["CiLX"][:-1]
    u = log["MPC_SimX"][1:, 7], log["simU"][:, 1]
    for _ in range(4):
        k1 = derivative(x, *u, p)
        k2 = derivative(x + h / 2 * k1, *u, p)
        k3 = derivative(x + h / 2 * k2, *u, p)
        k4 = derivative(x + h * k3, *u, p)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return (x - log["CiLX"][1:])[:, 3:6]


def fit(log, start):
    scale = np.array([start[n] for n in NAMES])

    def residual(q):
        return 100 * one_step_error(log, {**start, **dict(zip(NAMES, q * scale))}).ravel()

    q = least_squares(residual, np.ones(len(NAMES)), x_scale="jac", ftol=1e-15, xtol=1e-15, gtol=1e-15,
                      max_nfev=400).x
    return {**start, **{n: float(v) for n, v in zip(NAMES, q * scale)}}


def main():
    logs = {}
    for file in sorted(LOGS.glob("*/full_logs.npz")):
        with np.load(file) as f:
            failed = np.flatnonzero(f["simSolverDebug"][:, 4])
            n = failed[0] if len(failed) else len(f["simU"])  # up to the first failed solve
            logs[file.parent.name] = {"CiLX": f["CiLX"][:n + 1], "MPC_SimX": f["MPC_SimX"][:n + 1], "simU": f["simU"][:n]}
    released = repository_parameters()
    fitted = fit(logs[FIT_LOG], released)
    print("parameter      Config/EDGAR     behind the logs")
    for name in ["m", *NAMES]:
        print(f"  {name:4s} {released[name]:18.8g} {fitted[name]:18.8g}" + ("   (not fitted)" if name == "m" else ""))
    print("largest one-step error of v_lon [m/s], v_lat [m/s], yaw rate [rad/s]:")
    for name, log in logs.items():
        print(f"  {name[:66]:66s} {len(log['simU']):5d} steps" + (" (used in the fit)" if name == FIT_LOG else ""))
        for label, p in (("Config/EDGAR", released), ("behind the logs", fitted)):
            print(f"    {label:16s}", " ".join(f"{v:.1e}" for v in np.abs(one_step_error(log, p)).max(axis=0)))


if __name__ == "__main__":
    main()
