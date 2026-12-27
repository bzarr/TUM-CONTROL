"""Print the command-line arguments of every case, one per line: <name> <arguments>."""
import argparse
from pathlib import Path

LOGS = Path(__file__).resolve().parents[1] / "Papers_Plots" / "ACC24_SNMPC"
DIST = "NMPC_FdistSE_n15uph15y0.035v0.1vlt0.05yrt0.001p0.82023-09-17_15-50-35"
SDIST = "SNMPC_FdistSE_n10uph15v0.8vlt0.35yrt0.035p0.82023-09-17_15-55-13"
EXACT = {38: "SNMPC_FdistSE_n38uph10xy0.3y0.05vl0.8vlt0.8yr0.1d0.012023-09-18_19-33-29",
         10: "SNMPC_FdistSE_n10uph10xy0.3y0.05vl0.8vlt0.8yr0.1d0.012023-09-18_19-30-09"}
WRONG = {38: "SNMPC_FdistSE_n38uphvl0.8vlt0.8yr0.12023-09-18_18-43-32",
         10: "SNMPC_FdistSE_n10uphvl0.8vlt0.8yr0.12023-09-18_18-39-30"}
TRACKS = ("monteblanco", "modena", "lvms")


def replay(folder):
    return f"--disturbance playback --playback-log {LOGS / folder / 'full_logs.npz'}"


def acc_cases(uph=5):
    base = f"--time 120 --kappa 0.5 --uph {uph}"  # p = 0.8, Tu = 0.4 s in the paper
    yield f"acc_nmpc_none --controller nmpc {base}"
    yield f"acc_snmpc_none --controller snmpc {base}"
    yield f"acc_nmpc_dist --controller nmpc {base} {replay(DIST)}"
    yield f"acc_snmpc_dist --controller snmpc {base} {replay(SDIST)}"
    for label, logs in (("exact", EXACT), ("wrong", WRONG)):
        for uph, folder in logs.items():
            yield (f"acc_{label}_uph{uph} --controller snmpc --time 120 --kappa 0.5 --uph {uph} "
                   f"--stds 0.8 0.8 0.1 {replay(folder)}")


def iros_cases(seeds):
    for track in TRACKS:
        for ctrl in ("snmpc", "nmpc"):
            yield f"iros_{track}_{ctrl}_none --controller {ctrl} --track {track}"
        # not scored: "no disturbance" that the SNMPC also assumes (exactly 0 would remove the PCE variables)
        yield f"iros_{track}_snmpc_zero --controller snmpc --track {track} --stds 1e-4 1e-4 1e-5"
    for seed in range(seeds):
        for track in TRACKS:
            table2 = f"--track {track} --disturbance table2 --seed {seed}"
            yield f"iros_{track}_snmpc_correct_{seed} --controller snmpc --correct-assumption {table2}"
            yield f"iros_{track}_nmpc_table2_{seed} --controller nmpc {table2}"
        yield (f"iros_monteblanco_snmpc_eq7_{seed} --controller snmpc --correct-assumption "
               f"--disturbance eq7 --seed {seed}")
        wrong = f"--controller snmpc --disturbance table2 --seed {seed}"
        yield f"iros_monteblanco_snmpc_wrongdefault_{seed} {wrong}"
        yield f"iros_monteblanco_snmpc_wronglarge_{seed} {wrong} --stds 0.8 0.8 0.1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--demo", action="store_true", help="only the cases without random draws")
    parser.add_argument("--logs-vehicle", action="store_true",
                        help="vehicle parameters and Tu (15 nodes) that reproduce the ACC 2024 logs; not scored")
    args = parser.parse_args()
    cases = list(acc_cases(15 if args.logs_vehicle else 5)) + list(iros_cases(0 if args.demo else args.seeds))
    if args.logs_vehicle:
        cases = [case + " --vehicle logs" for case in cases]
    print("\n".join(cases))


if __name__ == "__main__":
    main()
