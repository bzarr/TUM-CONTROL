---
venue: IROS
year: 2024
repo: bzarr__TUM-CONTROL
url: https://github.com/bzarr/TUM-CONTROL
commit: f59dd02
paper: Adaptive Stochastic Nonlinear Model Predictive Control with Look-ahead Deep Reinforcement Learning for Autonomous Vehicle Motion Control
languages: Python (acados-generated C)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_case.py, docker/list_cases.py, docker/run_all.sh, docker/run_demo.sh, docker/metrics.py, docker/evaluate.py, docker/identify_vehicle.py
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: bundled (three tracks, authors' ACC 2024 logs with the noise realisation)
demo: closed-loop nominal NMPC and static stochastic NMPC (acados + HPIPM) on three race tracks, compared with the baselines of the IROS 2024 paper and with the authors' ACC 2024 logs
run_command: docker build -t osrr/bzarr__tum-control:demo . && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void --cpus=3 --memory=24g osrr/bzarr__tum-control:demo
result: partial
result_detail: "The RL agent (the paper's contribution) is not released, so only its static SNMPC baseline was run; verdict FAIL against the fixed criterion. Max lateral deviation without disturbance (paper): Monteblanco 0.760 (0.767) m, Modena 2.235 (0.988) m, LVMS 2.674 (0.808) m; with assumed noise set to 0 (post hoc, not scored) 0.770 / 0.998 / 0.833 m. With Table II noise, 10 seeds, median [min-max]: 0.993 [0.825-1.781] (0.977), 2.070 [1.209-3.718] (1.447), 3.780 [2.195-7.536] (1.246) m. No infeasible solve in 10 runs with the noise of Eq. 7 (the paper shows some)"
fixes: acados v0.4.3 and HPIPM built from source; torch added (imported, not in requirements.txt), Qt packages left out; WMPC switched off in a copied config; headless driver with the main.py loop; costfunction_type restored after reintialize_solver (never needed, no solve failed)
image_size: 2.0 GB
build_minutes: 4
work_minutes: 145
date: "2026-12-27"
---

## Summary

TUM-CONTROL contains a nominal NMPC and a stochastic NMPC (SNMPC, Polynomial Chaos Expansion) for an autonomous VW T7. The IROS 2024 paper adds an RL agent that adapts two SNMPC parameters online (the robustification factor kappa and the uncertainty propagation horizon Tu). **That agent is not in the repository** ("Coming soon: DRL driven adaptive SNMPC" in the README), so the adaptive half of every comparison in the paper stays open. No training was run.

What was run is the paper's *static SNMPC* baseline, in the paper's scenario, and, as support, the experiments of the authors' ACC 2024 paper, for which the repository has the logs.

- Everything builds and runs headless on the CPU. None of the closed-loop runs had a failed solve.
- **IROS baseline: FAIL against the criterion fixed before the first run** (1 of 4 checks holds). Monteblanco agrees with the paper; Modena and LVMS do not, and the infeasibility of Fig. 7 did not appear.
- The no-disturbance mismatch on Modena and LVMS disappears (1.0 % and 3.0 % from the paper) if the SNMPC also *assumes* no noise. The paper does not state this setting; this was found after the failed check and is not scored.
- **Later finding** (see "Test of this branch"): the vehicle and tyre parameters behind the authors' logs differ from those in `Config/EDGAR`. With them, and no assumed noise, the three no-disturbance values are reproduced within 2 mm. This was found after the failed check and is not scored.
- **ACC 2024 support:** my evaluator gives the paper's values on the authors' logs; three of four re-runs are within 10 % of them, the disturbed nominal NMPC is not (0.966 m against 1.279 m).

## Repository

- 19 commits on `main`, one Dependabot branch, no tags or releases, 3 issues/PRs. None contains the adaptive SNMPC or a policy for it.
- `Learning_To_Adapt/SafeRL_WMPC/_models` does hold trained PPO policies, but they choose *cost weights* (`rl_config.yaml`: `actions_file: .../_parameters/F.csv`). They belong to the weights-varying MPC of another paper (IV 2024) and were not used.
- `Papers_Plots/ACC24_SNMPC` holds the plot scripts and eight `full_logs.npz` of the ACC 2024 paper (arXiv 2310.18753), including the noise realisation.

## Steps

1. Read both papers (text and page images of the result figures). The static values of Figs. 5, 9 and 10 are the orange bars; the paper's percentages (18.73, 29.3, 31, 28.4 %) confirm the reading.
2. Checked history, branches, issues and forks' branch lists for the RL agent: not there.
3. Evaluated the authors' ACC logs, then wrote the criterion (`CRITERION.txt`, reproduced under Result) before the first scored run. Two 3 s smoke runs came first.
4. Build problems: the BLASFEO target is called `X64_INTEL_HASWELL`; pip tried to build a torch dependency from the PyTorch index (`No matching distribution found for flit_core`), solved by installing those dependencies from PyPI first.
5. `docker/run_case.py` repeats the loop of `main.py` with the upstream classes unchanged. Settings are changed in a copy of the YAML files. Noise uses the upstream playback mechanism.
6. Ran 104 cases (8 ACC, 96 IROS). Verdict FAIL; the criterion was not changed.
7. Diagnostics after the failure (not scored), see below.
8. Final image rebuilt, default demo run again: same metrics.

Settings of the static SNMPC (IROS Table III): 0.02 s simulation step, 0.08 s MPC step, Tp 3.04 s, Tu 2 s = 25 nodes, kappa 0.42 (`gamma` = 1/(1+kappa²) = 0.850), 110 s = 5500 steps, start index 0, static weights of `MPC_params.yaml`.

Choices of mine, because the paper does not give them: the assumed noise when there is no disturbance (repository default 0.8 m/s, 0.35 m/s, 0.035 rad/s); one common sigma for x and y; uniform draws from the ranges; the moving-average filter of the repository; seeds 0-9 instead of the authors' unpublished realisation; which wrong noise assumption to use.

## Result

Metric: maximum of the absolute lateral deviation of the true state, own code (`docker/metrics.py`), from saved states.

### IROS 2024 paper: static SNMPC

| Case | Paper | Own | |
|---|---|---|---|
| Monteblanco, no disturbance (Fig. 5) | 0.767 m | 0.760 m | -0.9 % |
| Modena, no disturbance (Fig. 9) | 0.988 m | 2.235 m | 2.26 times |
| LVMS, no disturbance (Fig. 10) | 0.808 m | 2.674 m | 3.31 times |
| Monteblanco, correct assumption | 0.977 m | median 0.993, range 0.825-1.781 m | paper inside |
| Modena, correct assumption | 1.447 m | median 2.070, range 1.209-3.718 m | paper inside |
| LVMS, correct assumption | 1.246 m | median 3.780, range 2.195-7.536 m | paper **below** the range |
| Constraints, Monteblanco (Fig. 4) | points inside the circle | combined acceleration > 1.05 in 0.000 % of steps | agrees |
| Solver status under Eq. 7 (Fig. 7) | static SNMPC infeasible for a few seconds | 0 of 10 runs with a failed solve | not reproduced |
| Adaptive SNMPC (all figures) | 0.772 / 0.794 / 1.036 m on Monteblanco | not run | not released |

| Check | Criterion | Verdict |
|---|---|---|
| I1 | no disturbance within 10 % on all three tracks | **FAIL** (Modena, LVMS) |
| I2 | paper value inside the 10-seed range on every track, median above the no-disturbance value | **FAIL** (LVMS outside; Modena median 2.070 < 2.235 m) |
| I3 | combined acceleration > 1.05 in at most 1 % of steps | ok |
| I4 | failed solves in at least 5 of 10 seeds under Eq. 7 | **FAIL** (0 of 10) |

Not scored, no paper value for these exact settings. Median and range of the 10 seeds with Table II noise:

| Track | Static SNMPC, correct assumption | Nominal NMPC, same noise |
|---|---|---|
| Monteblanco | 0.993 [0.825-1.781] m | 0.759 [0.624-1.123] m |
| Modena | 2.070 [1.209-3.718] m | 0.873 [0.801-1.295] m |
| LVMS | 3.780 [2.195-7.536] m | 1.136 [0.816-1.544] m |

In this scenario the nominal NMPC follows the line more closely than the static SNMPC; the IROS paper does not show a nominal NMPC. With a wrong assumption on Monteblanco: 0.721 [0.590-1.073] m when assuming (0.8, 0.35, 0.035) and 1.833 [1.380-2.335] m when assuming (0.8, 0.8, 0.1); the paper has 1.466 m without stating its assumption. Velocity error (RMSE) is 0.6 to 0.75 m/s throughout; the paper gives no number.

### ACC 2024 paper (support, other paper, same SNMPC)

Monteblanco, 120 s, Tu 0.4 s, p 0.8. The disturbed runs replay the authors' noise.

| Case | Paper Fig. 5 | Authors' log, my evaluator | Own run | Own / authors |
|---|---|---|---|---|
| NMPC, none | 0.764 m | 0.764 m | 0.769 m | 1.006 |
| SNMPC, none | 0.769 m | 0.769 m | 0.707 m | 0.920 |
| NMPC, disturbed | 1.279 m | 1.279 m | 0.966 m | **0.755** |
| SNMPC, disturbed | 0.782 m | 0.782 m | 0.800 m | 1.024 |

- A1 (evaluator) ok. A2 (own runs within 10 %) FAIL because of the disturbed NMPC. The order holds: with the same noise the SNMPC deviates less than the NMPC (0.800 against 0.966 m), by a smaller margin than in the paper.
- A3 (Fig. 6) FAIL: with the authors' noise, the horizon Tu = Tp gives 0 failed solves here; the authors' logs have 2766 (exact assumption) and 1063 (wrong assumption). Tu = 0.8 s has none in both.
- Solve times, indicative only (shared host, 3 parallel runs): NMPC 1.2 ms and SNMPC 8.0 ms mean in the first runs, up to 13-14 ms mean under load; paper Table I 1.049 and 5.8 ms. The upstream `generate_runtimes.py` runs and gives the bundled CSV (1.026 / 6.178 ms without disturbance), close to but not equal to Table I.

### Diagnostics after the failure (not scored)

| Question | Finding |
|---|---|
| Does the assumed noise explain "no disturbance"? | With assumed noise of about 0: 0.770 / 0.998 / 0.833 m, i.e. +0.4 / +1.0 / +3.0 % from the paper. With mid-range Table II noise: 0.748 / 3.089 / 4.404 m |
| Does Tu matter there? | Tu 0.4 s: 0.721 / 2.810 / 2.985 m, still far on Modena and LVMS |
| Is it the acados version? | v0.2.4 (September 2023, the month of the authors' logs) gives the same maxima within 0.06 m in the 8 ACC cases and the 2 failing IROS cases, and also no failed solve |
| Constraint also at the first node, as old acados did? | No change in the maxima |
| Folder names of the ACC logs say `uph15`, the paper says Tu 0.4 s (5 nodes) | 15 nodes: 0.746 / 0.838 m (none / disturbed), not closer overall. The first control of the authors' SNMPC log matches neither 5 nor 15 nodes |
| Same vehicle model as the authors' logs? | **No.** Stepping the repository's plant from each logged state with the logged inputs reproduces my logs to 1e-16, but the authors' logs only to 0.052 m/s in lateral velocity and 0.014 rad/s in yaw rate per step. Other integrators do not remove it. The logs were made with other vehicle or tyre parameters, or another version of the model |

The different vehicle model may explain the remaining differences (A2, A3, I4, LVMS). This was still open when the table was written; the parameters were identified later, see "Test of this branch".

### Demo output (default command, end)

```
  modena static SNMPC, none, assumes 0   lat max   0.998 mean 0.234 ...
    not scored (added after the first run): own/paper 1.010
[demo] ACC 2024 support: A1 ok, A2 FAIL, A3 FAIL
[demo] IROS 2024 baseline: I1 FAIL, I2 not run, I3 not run, I4 not run
[demo] RESULT: FAIL
```

Full set (`docker/run_all.sh`): `I1 FAIL, I2 FAIL, I3 ok, I4 FAIL`, `RESULT: FAIL`.

### Findings in the code

- `reintialize_solver` in `NMPC_class.py` and `SNMPC_class.py` assigns the fourth return value of `acados_settings`, the OCP object, to `self.costfunction_type`. After one failed solve the comparisons with `'NONLINEAR_LS'` are false, so the reference is never sent to the solver again. Tested by calling it once: the first control goes from (0.94, 0.001) to (-79.1, -0.322) and returns to (0.94, 0.001) when the string is restored. It had no effect on the numbers above because no solve failed.
- `requirements.txt` lacks torch (imported by both controllers) and stable-baselines3 (needed because `enable_WMPC` is `True` by default).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/bzarr__TUM-CONTROL.git
cd bzarr__TUM-CONTROL
docker build -t tum-control:demo .
docker run --rm --cpus=3 --memory=24g tum-control:demo                 # 17 cases, 6 to 10 min; prints FAIL, exit code 1
mkdir -p out && chmod 777 out
docker run --rm --cpus=3 --memory=24g -v "$PWD/out:/out" -e OUT_DIR=/out \
    tum-control:demo bash docker/run_all.sh                            # all 107 cases, 1 to 2 h
```

The build uses 2 jobs (`--build-arg JOBS=2`) and needs AVX2 on the CPU; otherwise add `--build-arg BLASFEO_TARGET=GENERIC --build-arg HPIPM_TARGET=GENERIC` (not tested).

## Limitations / notes

- Open: the adaptive SNMPC, its policy, Figs. 1 and 8, and the adaptive half of Figs. 4 to 7, 9 and 10.
- The seeded comparison is statistical: the paper reports one unpublished noise realisation per case.
- Runs are deterministic: a repeated seeded case and the repeated default demo gave the same metrics (solve times differ).
- The scored runs used the image before the last rebuild. The rebuild added the three unscored "assumes 0" cases, changed how `evaluate.py` prints an incomplete set, and tidied one variable used only after a failed solve; the default demo was repeated on the final image.
- The other plot scripts of the ACC paper need LaTeX and were not run; their numbers were computed from the same logs.
- Runs used `--cpus=3 --memory=24g`, `NVIDIA_VISIBLE_DEVICES=void`, no GPU and no licensed solver.

## Test of this branch

Done on 2026-12-27 on the same computer (3 CPU cores, 24 GB, no GPU), after the verdict above. **Nothing in this section is
scored, and the criterion and the verdict (FAIL) are unchanged.**

**Changes to the Docker files.** `docker/identify_vehicle.py` is new, and `run_case.py` and `list_cases.py` have the options
`--vehicle logs` and `--logs-vehicle`. The 17 cases of the default demo and their checks did not change.

### The vehicle behind the published logs

The question was under which convention the authors' ACC 2024 logs follow from the vehicle model. No change of integrator, step
order, input (acceleration of the current or the next node), combined slip or load transfer explains them, and in the git
history (first commit February 2024, the logs are from September 2023) the parameter files never changed. A least-squares fit
of eleven parameters to one log (nominal NMPC, no disturbance) does, with the equations of the repository:

| | lf | lr | Iz | Bf | Cf | Df | Ef | Br | Cr | Dr | Er |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `Config/EDGAR` | 1.484 | 1.644 | 13600 | 10 | 1.3 | 15591.427 | 0.97 | 10 | 1.6 | 24629.523 | 0.97 |
| behind the logs | 1.724 | 1.247 | 35000 | 10 | 1.0 | 10840.815 | -5 | 12.4 | 1.8 | 24638.796 | -5 |

- The largest one-step error falls from 5.2e-2 m/s and 2.7e-2 rad/s to 3e-16 (rounding), also in the seven logs that were not used
  in the fit (the two logs with failed solves: up to the first failure). The mass, when fitted too, stays at 2520 kg.
- **These are published values.** The first arXiv version of the EDGAR paper (2309.15492v1, 27 September 2023, Tables 6 and 7) has lf 1.724,
  lr 1.247, B 10 / 12.4, C 1 / 1.8, E -5 / -5, and its front peak 1.1 Fz,f (with l = 3.128 m) is 10840.8; we compared them after the fit. The second version (16 January 2024) has the values of
  `Config/EDGAR`. So the vehicle was identified again between the experiments and the release. There are two exceptions: Iz is 13600 in both versions and 35000 behind the logs, and the rear peak 2.1 Fz,r of the
  first version would be 28612, not 24638.8.
- The prediction model of the MPC uses the same values: the first control of the nominal NMPC agrees with the log to 1e-15.
- **Horizon of the two SNMPC logs of Fig. 5.** Of all horizons from 0 to 38 nodes, only 15 nodes (1.2 s) gives their first control
  (1.31684904, -0.14321384). The folder names say `uph15`; the paper says 0.4 s (5 nodes).

Closed loop with these parameters (`--vehicle logs`), maximum lateral deviation:

| Case | Paper | `Config/EDGAR` | Parameters behind the logs |
|---|---|---|---|
| IROS, no disturbance, assumed noise 0: Monteblanco | 0.767 m | 0.770 m | **0.765 m** |
| same, Modena | 0.988 m | 0.998 m | **0.988 m** |
| same, LVMS | 0.808 m | 0.833 m | **0.808 m** |
| IROS, no disturbance, default assumed noise: three tracks | 0.767 / 0.988 / 0.808 m | 0.760 / 2.235 / 2.674 m | 0.779 / 2.094 / 2.481 m |
| ACC, NMPC, none | 0.764 m | 0.769 m | **0.764 m** |
| ACC, NMPC, disturbed | 1.279 m | 0.966 m | **1.279 m** |
| ACC, SNMPC, none | 0.769 m | 0.707 m (5 nodes) | 0.754 m (5 nodes), **0.769 m** (15 nodes) |
| ACC, SNMPC, disturbed | 0.782 m | 0.800 m (5 nodes) | 0.700 m (5 nodes), **0.783 m** (15 nodes) |

The path of the four ACC runs (SNMPC with 15 nodes) stays within 0.08 m of the logs for the whole 120 s.
Without disturbance the nominal NMPC gives 0.764 / 0.988 / 0.808 m on the three tracks, the same as the SNMPC that assumes no
noise. So the paper's three values fit "no noise assumed" and these vehicle parameters, and we ask the authors if this is right.

**Seeded runs with these parameters** (same seeds 0 to 9 and noise of Table II as above; median and range of the maximum lateral deviation):

| Track | Paper | Static SNMPC, correct assumption | Nominal NMPC, same noise |
|---|---|---|---|
| Monteblanco | 0.977 m | 0.954 [0.705-2.972] m | 1.007 [0.766-1.602] m |
| Modena | 1.447 m | 1.954 [1.330-4.742] m | 1.005 [0.834-1.115] m |
| LVMS | 1.246 m | 3.848 [1.869-8.368] m | 0.897 [0.672-1.155] m |

LVMS stays outside the range. With the noise of Eq. 7 on Monteblanco, 6 of 10 runs now have failed solves (none with
`Config/EDGAR`). In these six runs the vehicle later leaves the line by more than 50 m, which ends the run; the paper shows a few seconds of
infeasibility and does not describe this.

**ACC Fig. 6.** With these parameters, Tu = Tp and the exact assumption gives failed solves from step 4803 on (authors' log: from step
2507), and Tu = Tp with the wrong assumption none (log: from step 4853). The two cases with Tu = 0.8 s also fail here (from steps
5304 and 4949), and not in the logs. In these four cases the path leaves the log earlier, after 120 to 4753 steps. With the
acceleration constraint also at the first node, as in older acados versions, the wrong assumption agrees better (Tu = 0.8 s: no failure and 2.824 m as in the log; Tu = Tp: failures
from step 4896), but the exact one does not. So this part is only partly explained; the acados version of the logs is not known.

### `reintialize_solver` when a solve really fails

Suggested change: `self.costfunction_type` becomes `self.ocp` in the assignment, as in `__init__` (one word in each of the two classes).

- Direct call (one solve, re-initialise, same solve again), released code: the first control goes from (0.94, 0.001) to (-79.1, -0.322) for the NMPC and from
  (0.99, 0.322) to (-79.1, -0.322) for the SNMPC. With the string restored both return to the first value.
- The six runs with failed solves (Eq. 7, parameters behind the logs, seeds 0, 1, 3, 4, 8, 9), with the released classes and with a copy that has the
  change. The first solve after the first failure succeeds in both. Its cost is 7172, 15139, 15699, 3289, 15803, 21036 with the
  released code, which has lost the reference, and 245, 28, 53, 1689, 614, 11046 with the change.
- **The change does not decide the outcome:** the vehicle leaves the line by more than 50 m in 5 of the 6 runs with the released code, and in all 6 with the
  change. If the new solver also starts from the current state at all nodes (`reset` instead of `set_initial_state`), it is 5 of 6.
- The change was tested in closed loop only for the SNMPC; no solve of the nominal NMPC failed.

### `requirements.txt`

With the released list (plus torch) the default `enable_WMPC: True` stops with `No module named 'stable_baselines3'`. With torch 2.1.2 and
stable-baselines3 2.2.1, the versions stored in the trained models of the repository, both controllers run 10 s with the weights-varying part switched on.

### Default demo from a fresh clone

Fresh clone of this branch, image built (the unchanged layers with acados and the Python packages came from the build cache).

- Default command: 17 cases in 11.3 minutes, no failed solve, every deviation equal to the table under Result to the printed digits, `A1 ok, A2 FAIL, A3 FAIL`,
  `I1 FAIL`, `RESULT: FAIL`, exit code 1, as expected.
- `docker/identify_vehicle.py`: 13 s, the values of the table above.
- `docker/run_all.sh --demo --logs-vehicle`: 13 minutes, the bold values of the table above (ACC with 15 nodes: 0.764, 0.769, 1.279, 0.783 m), exit code 0, "NOT SCORED".

### Not done

- No repeat of the 90 seeded cases with `Config/EDGAR`, no run of the R2NMPC, no evaluation of the weights-varying MPC (only the 10 s above), no training.
- The noise of the IROS figures is not published, so the seeded runs stay a statistical comparison.

## Reviewer note (2026-12-27)

- Maximum lateral deviation computed again from the saved states with a second definition (along the yaw of the reference, and as distance to the reference path): no disturbance
  0.75 / 2.22 / 2.67 m, noise of Table II median 0.99 / 2.05 / 3.77 m for Monteblanco / Modena / LVMS, and the authors' ACC logs within 0.02 m of their paper. The conclusions do not change.
- None of the 10 runs with Eq. 7 has a failed solve; the authors' two logs with Tu = Tp have 2766 and 1063. The effect of `reintialize_solver` is in `reinit.log` for both controllers.
- The criterion file is older than the first scored run and unchanged. The setting "assumes 0" was found afterwards and does not count. Result: **partial**.
