#!/usr/bin/env python3
"""Compare the saved runs with the IROS 2024 and the ACC 2024 paper and print the verdict."""
import sys
from pathlib import Path

import numpy as np
from list_cases import DIST, LOGS, SDIST, TRACKS
from metrics import metrics

SEEDS = range(10)
# IROS 2024, Fig. 5 (Monteblanco), Fig. 9 (Modena), Fig. 10 (LVMS): static SNMPC, max |lateral deviation| [m]
IROS_NONE = {"monteblanco": 0.767, "modena": 0.988, "lvms": 0.808}
IROS_CORRECT = {"monteblanco": 0.977, "modena": 1.447, "lvms": 1.246}
# ACC 2024, Fig. 5 and the authors' logs behind it
ACC = {
    "acc_nmpc_none": (0.764, "NMPC_FnodistSE_n10uph15v0.8vlt0.35yrt0.035p0.82023-09-17_16-06-27"),
    "acc_snmpc_none": (0.769, "SNMPC_FnodistSE_n10uph15v0.8vlt0.35yrt0.035p0.82023-09-17_16-03-35"),
    "acc_nmpc_dist": (1.279, DIST),
    "acc_snmpc_dist": (0.782, SDIST),
}


def row(name, m):
    first = f" (first at step {m['first_failed']})" if m["failed"] else ""
    end = "" if m["complete"] else f", STOPPED after {m['steps']} steps"
    print(f"  {name:38s} lat max {m['lat_max']:7.3f} mean {m['lat_mean']:.3f} "
          f"p25/50/75 {m['lat_p25']:.3f}/{m['lat_median']:.3f}/{m['lat_p75']:.3f} m | "
          f"vel max {m['vel_max']:.2f} rmse {m['vel_rmse']:.2f} m/s | comb max {m['comb_max']:.3f} "
          f">1 {100 * m['comb_over_1']:.2f} % >1.05 {100 * m['comb_over_105']:.2f} % | "
          f"failed {m['failed']}{first}{end} | solve {m['t_mean']:.2f}/{m['t_max']:.2f} ms")


def group(runs, prefix):
    names = [f"{prefix}_{s}" for s in SEEDS]
    return [runs[n] for n in names if n in runs]


def spread(label, ms, paper=""):
    if not ms:
        return
    v = np.array([m["lat_max"] for m in ms])
    print(f"  {label:40s} n={len(v):2d} min {v.min():.3f} median {np.median(v):.3f} max {v.max():.3f} m; "
          f"runs with failed solves {sum(m['failed'] > 0 for m in ms)}, not finished "
          f"{sum(not m['complete'] for m in ms)}; comb >1.05 "
          f"{100 * np.mean([m['comb_over_105'] for m in ms]):.2f} %; vel rmse "
          f"{np.mean([m['vel_rmse'] for m in ms]):.2f} m/s; solve mean {np.mean([m['t_mean'] for m in ms]):.2f} ms"
          f" {paper}")


def evaluate_acc(runs):
    print("== ACC 2024 paper (support) ==")
    checks = {"A1": True, "A2": True}
    for name, (paper, folder) in ACC.items():
        log = metrics(LOGS / folder / "full_logs.npz")
        checks["A1"] &= abs(log["lat_max"] - paper) <= 0.001
        row("authors' log " + name[4:], log)
        if name not in runs:
            checks["A2"] = None
            continue
        own = runs[name]
        row("own run      " + name[4:], own)
        ratio = own["lat_max"] / log["lat_max"]
        if len(own["lat"]) == len(log["lat"]):
            diff = np.sqrt(np.mean((own["lat"] - log["lat"]) ** 2))
            print(f"    paper {paper:.3f} m, own/authors {ratio:.3f}, RMS difference of |lat dev| over time {diff:.4f} m")
        if checks["A2"] is not None:
            checks["A2"] &= abs(ratio - 1) <= 0.10 and own["complete"]
    fig6 = [f"acc_{k}_uph{u}" for k in ("exact", "wrong") for u in (38, 10)]
    if all(n in runs for n in fig6):
        for n in fig6:
            row(n, runs[n])
        checks["A3"] = all((runs[n]["failed"] > 0) == n.endswith("38") for n in fig6)
    else:
        checks["A3"] = None
    return checks


def evaluate_iros(runs):
    print("== IROS 2024 paper: static SNMPC and nominal NMPC (the RL agent is not released) ==")
    none_ok, correct_ok = [], []
    for track in TRACKS:
        base = runs.get(f"iros_{track}_snmpc_none")
        if base is None:
            continue
        row(f"{track} static SNMPC, none", base)
        print(f"    paper {IROS_NONE[track]:.3f} m, own/paper {base['lat_max'] / IROS_NONE[track]:.3f}")
        none_ok.append(base["complete"] and abs(base["lat_max"] / IROS_NONE[track] - 1) <= 0.10)
        if f"iros_{track}_nmpc_none" in runs:
            row(f"{track} nominal NMPC, none", runs[f"iros_{track}_nmpc_none"])
        if f"iros_{track}_snmpc_zero" in runs:
            zero = runs[f"iros_{track}_snmpc_zero"]
            row(f"{track} static SNMPC, none, assumes 0", zero)
            print(f"    not scored (added after the first run): own/paper {zero['lat_max'] / IROS_NONE[track]:.3f}")
        ms = group(runs, f"iros_{track}_snmpc_correct")
        spread(f"{track} static SNMPC, correct", ms, f"[paper {IROS_CORRECT[track]:.3f} m]")
        spread(f"{track} nominal NMPC, same noise", group(runs, f"iros_{track}_nmpc_table2"))
        if len(ms) == len(SEEDS):
            v = [m["lat_max"] for m in ms]
            correct_ok.append(min(v) <= IROS_CORRECT[track] <= max(v) and np.median(v) > base["lat_max"])
    spread("monteblanco static, assumes 0.8/0.35/0.035", group(runs, "iros_monteblanco_snmpc_wrongdefault"))
    spread("monteblanco static, assumes 0.8/0.8/0.1", group(runs, "iros_monteblanco_snmpc_wronglarge"))
    eq7 = group(runs, "iros_monteblanco_snmpc_eq7")
    spread("monteblanco static SNMPC, Eq. 7", eq7)
    checks = {"I1": all(none_ok) if len(none_ok) == 3 else None,
              "I2": all(correct_ok) if len(correct_ok) == 3 else None, "I3": None, "I4": None}
    ms = group(runs, "iros_monteblanco_snmpc_correct")
    if len(ms) == len(SEEDS):
        over = sum(m["comb_over_105"] * (m["steps"] + 1) for m in ms) / sum(m["steps"] + 1 for m in ms)
        print(f"  I3: combined acceleration > 1.05 in {100 * over:.3f} % of the steps")
        checks["I3"] = over <= 0.01
    if len(eq7) == len(SEEDS):
        checks["I4"] = sum(m["failed"] > 0 for m in eq7) >= 5
    return checks


def main():
    out = Path(sys.argv[1])
    runs = {p.stem: metrics(p) for p in sorted(out.glob("*.npz"))}
    acc = evaluate_acc(runs)
    iros = evaluate_iros(runs)
    if any(m["vehicle"] == "logs" for m in runs.values()):
        print("[demo] vehicle parameters behind the ACC 2024 logs: found after the criterion had failed, NOT SCORED")
        return 0
    word = {True: "ok", False: "FAIL", None: "not run"}
    print("[demo] ACC 2024 support: " + ", ".join(f"{k} {word[v]}" for k, v in acc.items()))
    print("[demo] IROS 2024 baseline: " + ", ".join(f"{k} {word[v]}" for k, v in iros.items()))
    if False not in iros.values() and None in iros.values():
        print("[demo] RESULT: INCOMPLETE (docker/run_all.sh runs all four IROS checks)")
        return 0
    passed = all(iros.values())
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
