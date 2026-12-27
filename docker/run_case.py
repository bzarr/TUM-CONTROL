#!/usr/bin/env python3
"""Run one headless closed-loop case of TUM-CONTROL and save the states.

This is the loop of main.py with the controller, track, horizon, disturbance and
SNMPC settings chosen on the command line instead of by editing the YAML files.
The upstream classes are imported unchanged; the YAML files are copied to the
working directory and changed there.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO = Path(os.environ.get("TUM_CONTROL_DIR", "/opt/tum-control"))
sys.path.insert(0, str(REPO))

# Order of the ranges: x, y, yaw, v_lon, v_lat, yaw rate, steering angle
RANGES = {
    # IROS 2024, Table II
    "table2": ([0.1, 0.1, 0.008, 0.5, 0.5, 0.04, 0.001], [0.3, 0.3, 0.017, 1.0, 1.0, 0.08, 0.0017]),
    # IROS 2024, Eq. 7: larger v_lon, v_lat, yaw rate, the others as in Table II
    "eq7": ([0.1, 0.1, 0.008, 0.8, 0.7, 0.05, 0.001], [0.3, 0.3, 0.017, 1.5, 1.2, 0.08, 0.0017]),
}
# Vehicle and tyre parameters behind the authors' ACC 2024 logs, identified with docker/identify_vehicle.py.
# Except Iz and Dr, they are those of the first version of the EDGAR paper (arXiv 2309.15492v1, Tables 6 and 7);
# Config/EDGAR has those of the second version.
LOGS_VEHICLE = {"lf": 1.724, "lr": 1.247, "l": 2.971, "Iz": 35000.0}
LOGS_TYRES = {"front": {"Bf": 10.0, "Cf": 1.0, "Df": 10840.815, "Ef": -5.0},
              "rear": {"Br": 12.4, "Cr": 1.8, "Dr": 24638.796, "Er": -5.0}}
SWITCH_S = 30.0  # the standard deviations are redrawn every 30 s (Table III)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controller", choices=["nmpc", "snmpc"], required=True)
    p.add_argument("--track", choices=["monteblanco", "modena", "lvms"], default="monteblanco")
    p.add_argument("--time", type=float, default=110.0, help="simulated time [s]")
    p.add_argument("--uph", type=int, default=25, help="uncertainty propagation horizon [nodes of 0.08 s]")
    p.add_argument("--kappa", type=float, default=0.42, help="robustification factor, sqrt((1-p)/p)")
    p.add_argument("--stds", type=float, nargs=3, default=[0.8, 0.35, 0.035],
                   help="std of v_lon, v_lat, yaw rate assumed by the SNMPC")
    p.add_argument("--disturbance", choices=["none", "playback", *RANGES], default="none")
    p.add_argument("--playback-log", help="full_logs.npz with the disturbance to replay")
    p.add_argument("--vehicle", choices=["repository", "logs"], default="repository",
                   help="parameters of plant and prediction: Config/EDGAR, or those behind the ACC 2024 logs")
    p.add_argument("--correct-assumption", action="store_true",
                   help="give the SNMPC the std that is being simulated")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--upstream-reinit", action="store_true",
                   help="keep the upstream behaviour after a failed solve (reference no longer updated)")
    p.add_argument("--out", required=True, help="output .npz")
    return p.parse_args()


def make_disturbance(args, n_steps, ts):
    """Return the noise on the measured state (n, 7) and the std used at every step (n, 7)."""
    if args.disturbance == "none":
        return np.zeros((n_steps, 7)), np.zeros((n_steps, 7))
    if args.disturbance == "playback":
        noise = np.load(args.playback_log)["sim_disturbance_state_estimation"][:n_steps]
        if len(noise) < n_steps:
            raise ValueError("the playback log is shorter than the simulation")
        return noise.copy(), np.tile(noise.std(axis=0), (n_steps, 1))
    low, high = (np.array(v) for v in RANGES[args.disturbance])
    rng = np.random.default_rng(args.seed)
    block = int(round(SWITCH_S / ts))
    stds = np.zeros((n_steps, 7))
    for start in range(0, n_steps, block):
        draw = rng.uniform(low, high)
        draw[1] = draw[0]  # one common value for x and y ("sigma_x,y")
        stds[start:start + block] = draw
    return rng.standard_normal((n_steps, 7)) * stds, stds


def write_config(args, workdir):
    """Copy the upstream configuration and set the case in the copy."""
    config = workdir / "Config"
    shutil.copytree(REPO / "Config", config)
    mpc_file = config / "EDGAR" / "MPC_params.yaml"
    mpc = yaml.safe_load(mpc_file.read_text())
    mpc["enable_WMPC"] = False
    mpc["uncertainty_propagation_horizon"] = args.uph
    mpc["gamma"] = 1.0 / (1.0 + args.kappa ** 2)
    mpc["stds"] = [0.0, 0.0, 0.0, *args.stds, 0.0, 0.0]
    mpc_file.write_text(yaml.safe_dump(mpc))
    if args.vehicle == "logs":
        for name in ("veh_params_sim.yaml", "veh_params_pred.yaml"):
            file = config / "EDGAR" / name
            file.write_text(yaml.safe_dump({**yaml.safe_load(file.read_text()), **LOGS_VEHICLE}))
        file = config / "EDGAR" / "pacejka_params.yaml"
        file.write_text(yaml.safe_dump({**yaml.safe_load(file.read_text()), "tire_params": LOGS_TYRES}))
    sim = yaml.safe_load((config / "EDGAR" / "sim_main_params.yaml").read_text())
    sim.update(
        T=args.time,
        live_visualization=0,
        trajectory_path=str(REPO / "Trajectories") + "/",
        track_file=f"track_{args.track}.json",
        ref_traj_file=f"reftraj_{args.track}_edgar.json",
        simulate_disturbances=False,
        simulate_state_estimation=False,
    )
    return str(config) + "/", sim


def main():
    args = parse_args()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.playback_log:
        args.playback_log = str(Path(args.playback_log).resolve())
    workdir = out.with_suffix(".work")  # acados writes its generated C code here
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir()
    os.chdir(workdir)

    from Utils.MPC_sim_utils import LonLatDeviations, PlannerEmulator
    from Utils.SimulationMode_main_class import MPC_Sim
    from Vehicle_Simulator.VehicleSimulator import PassengerVehicleSimulator
    if args.controller == "nmpc":
        from Model_Predictive_Controller.Nominal_NMPC.NMPC_class import (
            Nonlinear_Model_Predictive_Controller as Controller)
    else:
        from Model_Predictive_Controller.Stochastic_NMPC.SNMPC_class import (
            Stochastic_Nonlinear_Model_Predictive_Controller as Controller)

    config_path, sim_params = write_config(args, workdir)
    sim = MPC_Sim(sim_params, str(workdir) + "/")
    vehicle = PassengerVehicleSimulator(config_path, sim_params, sim.Ts)
    x_true = sim.set_Vehicle(vehicle)
    n_steps = sim.Nsim
    noise, noise_std = make_disturbance(args, n_steps, sim.Ts)
    if args.disturbance != "none":
        # the upstream playback mechanism, fed with the array made above
        sim.state_estimation_sim = True
        sim.playback_disturbance = True
        sim.sim_disturbance_state_estimation = noise
    mpc = Controller(config_path, "EDGAR/MPC_params.yaml", sim_params, sim.X0_MPC)
    cost_type = mpc.costfunction_type

    states = np.full((n_steps + 1, 7), np.nan)
    states[0] = x_true
    accel = np.zeros(n_steps + 1)
    reference = np.full((n_steps, 4), np.nan)
    inputs = np.full((n_steps, 2), np.nan)
    stats = np.full((n_steps, 5), np.nan)
    done = n_steps
    x_meas = sim.X0_MPC
    start = time.time()
    for i in range(n_steps):
        if args.controller == "snmpc" and args.correct_assumption:
            mpc.stds = [0.0, 0.0, 0.0, *noise_std[i, 3:6], 0.0, 0.0]
        _, ref = PlannerEmulator(sim.ref_traj_set, sim.current_pose, sim.N + 1, sim.Tp, loop_circuit=True)
        u0, pred, stat = mpc.solve(ref)
        stats[i] = stat
        if stat[-1] != 0:
            mpc.reintialize_solver(x_meas)
            if not args.upstream_reinit:
                mpc.costfunction_type = cost_type
        x_meas, _, x_next, _ = sim.sim_step(i, states[i], u0, pred)
        x_meas = sim.StateEstimation(x_meas)
        mpc.set_initial_state(x_meas)
        states[i + 1] = x_next
        accel[i + 1] = pred[1, 7]
        inputs[i] = u0
        reference[i] = [ref["pos_x"][0], ref["pos_y"][0], ref["ref_yaw"][0], ref["ref_v"][0]]
        lateral = LonLatDeviations(x_next[2], x_next[0], x_next[1], *reference[i, :2])[1]
        if not np.all(np.isfinite(x_next)) or abs(lateral) > 50.0:
            done = i + 1
            break
    wall = time.time() - start
    np.savez_compressed(
        out, CiLX=states[:done + 1], accel=accel[:done + 1], simREF=reference[:done], simU=inputs[:done],
        simSolverDebug=stats[:done], noise=noise[:done], noise_std=noise_std[:done],
        meta=json.dumps(dict(vars(args), steps_planned=n_steps, steps_done=done, wall_s=wall)))
    shutil.rmtree(workdir, ignore_errors=True)
    print(f"[case] {out.stem}: {done}/{n_steps} steps in {wall:.0f} s, failed solves {int((stats[:done, 4] != 0).sum())}")


if __name__ == "__main__":
    main()
