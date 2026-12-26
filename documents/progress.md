# Progress

## Phase 0 ? Complete

Python 3.11.9 venv created. Installed and import-checked torch 2.16.0+cpu, gymnasium 1.4.0, pygame 2.6.1, numpy, pandas, scipy, matplotlib, imageio, pytest, ruff, and pyarrow. CUDA unavailable. Downloaded official FlyWire v783 `proofread_connections_783.feather` (852,022,274 bytes; SHA-256 recorded in connectome provenance).

## Phase 1 ? Circuit extracted; awaiting checkpoint review

Downloaded public neuron annotations, inspected connectivity schema, and extracted the thresholded sensory-to-descending path subgraph. See `data/processed/stats.json` and `documents/connectome_provenance.md`. Stop here for review before implementing Phase 2.

## Phase 2 ? Implemented and verified; awaiting review

- Added circuit loader, sparse recurrent `FlyWiredPolicy`, Dale constrained mode, random rewired control, dense parameter matched control, and parameter audit helper.
- Added three policy tests covering hard mask preservation after an optimizer step, Dale signs and shapes, exact random edge/in-degree matching, and dense parameter tolerance.
- Verification: `3 passed` in 7.16 seconds.
- Paused here before Phase 3 as requested by the checkpoint sequence.

## Phase 3 ? Implemented and validated; awaiting review

- Added `FlySwatterEnv` with seeded arena dynamics, angular size and analytically derived angular expansion features split by left/right visual hemifield, four discrete actions, jump cooldown, strike/dodge/spam/sugar rewards, and RGB rendering.
- Gymnasium `check_env` passed. Observation is float32 shape (8,), actions are discrete 0?3.
- Paused here before Phase 4 per checkpoint sequence.

## Phase 4 ? 300k-step run completed; results generated

Three seeds (11, 22, 33), three model arms, 300,000 environment steps per arm/seed. Final evaluation and OOD metrics are in `results/ood_metrics.csv`; checkpoint files are saved per arm and seed. Plots are in `results/benchmark_plots.png` and `results/ood_generalization.png`. The current curve CSV contains final checkpoints only: the periodic reporting condition landed only at 300,000 with 4,096-step chunks, so this run does not provide a valid early sample-efficiency curve. Treat OOD fast-swatter results cautiously: all policies had zero dodge rate but 100% survival, indicating the current scenario generator may not create effective fast-threat encounters.

## Phase 2?4 audit remediation (sanity checkpoint; not approved for full sweep)

- Replaced dense masked recurrent parameters with edge-indexed trainable weights; raw tensor element and active trainable parameter counts are now separated. Input projection is masked to annotated LC4/LPLC2 sensory nodes, with all 8 channels routed only through these nodes. Random sparse uses identical edge count, target in-degree profile, and sensory-node budget. Dense sizing targets active rather than raw parameters.
- Recurrent weights use per-target fan-in scaling. Dale init probe (K=4): hidden mean 0.001, std 0.265, saturation |h|>.95 = 0%; recurrent grad norm 0.00095, finite. Tests: 4 passed.
- Fixed logging to threshold-triggered evaluation. One-seed sanity run: 50k steps per model, evaluation checkpoints every ~10k. Curve file currently holds these evaluations. Do not interpret as a full scientific result: returns are noisy/non-monotonic and action-use policies collapse in different ways.
- Environment swatters now aim near the fly, have encounter tracking and swept segment collision detection. In 20 episode baselines, fast scenario random: 1.05 encounters, 35% squash, 783 mean survival steps; cruise: 1.20 encounters, 55% squash, 545 mean survival. Multi scenario random: 1.75 encounters, 65% squash, 425 mean survival; cruise: 1.85 encounters, 75% squash, 307 mean survival.
- This is the required stop point. No full multi-seed rerun and no Phase 5 work.


## Accepted calibration and sanity run plan (2026-12-25)

User accepted the current Normal/Fast/Multi environment calibration for the single-seed PPO sanity check. Physics limitation: the Giant Fiber jump instantaneously displaces the fly perpendicular to the nearest swatter trajectory; the swept collision test does not sweep the jump arc. All policy arms use the same environment. The connectome loader aggregates duplicate `(pre, post)` rows, reports 0 `MIXED` transmitter pairs, 2,992 unique edges, and 39,846 summed synapses.


## Single-seed PPO sanity run completed (2026-12-25)

One seed (11), 100,000 steps per architecture, 2,048 rollout chunks, 20 deterministic Normal evaluation episodes at ~20k checkpoints. Runtime: 708.4 seconds (11m 48s) for training/checkpoints; final 20-episode OOD evaluation and plotting took additional time. Dale's Law enabled on Fly-Wired. See `results/learning_curve_metrics.csv`, `results/ood_metrics.csv`, `results/parameter_audit.csv`, and `results/benchmark_plots.png`. CPU runtime estimate by linear scaling: ~35m 24s for three seeds and ~59m for five, excluding small setup/plot overhead.

Final deterministic Normal action usage showed no Giant Fiber jump learning: Fly-Wired 0% jump, Random-Sparse 0%, Dense 0%. Evaluation was noisy and most arms still had high squash rates; no claim of robust learning or biological advantage is made.


## Dodge metric audit and corrected one-seed report

Both prior evaluators reported `mean(dodges > 0 per episode)`, so values were quantized in increments of 1/episode_count. They now report the primary `dodge_rate = sum(dodges)/sum(encounters)` and a separately named `episode_dodge_rate`. The 100k seed-11 run was repeated with this metric. Runtime measured 523.54 seconds (8m 43.54s) for all three arms. Final normal event dodge rates: Fly-Wired 0.625, Random-Sparse 0.700, Dense 0.444. No arm selected Jump in Normal deterministic evaluation.

Normal eye-ablation (zero LC4/LPLC2 channels) did not show a convincing sensory dependence: Fly-Wired true dodge rate 0.592 -> 0.568 and survival 186 -> 200 steps. This strongly suggests its current policy is mainly a fixed steering strategy, not a demonstrated visual escape policy. Random-Sparse and Dense also show no meaningful eye-ablation change. The results do not support starting the full sweep yet.


## Dodge/action logging audit and paired eye ablation (2026-12-25)

`evaluate_ood.py` previously reset its action counter inside the per-episode loop, so the saved `action_pct` represented only the final episode, not all 20. That explained the apparent 100% right/left behavior and invalid comparisons. It now accumulates action counts over all 30 fixed seeds. The earlier normal/blind metric difference itself is valid: same seed list and deterministic setup, with different actions caused by the visual ablation. A constant action-2 paired-seed test passes bit-identically. PPO `act()` passes no recurrent state, so each environment step initializes hidden state to zero; there is no hidden-state leakage, but the policy does not maintain cross-step recurrent memory.

The eye ablation was rerun paired over seeds 7000?7029. Normal -> blind event dodge rate / mean survival / squash rate: Fly-Wired 0.707 -> 0.576 / 315 -> 178 / 0.767 -> 0.933; Random-Sparse 0.578 -> 0.400 / 171 -> 79 / 0.900 -> 1.000; Dense 0.517 -> 0.412 / 143 -> 80 / 0.967 -> 1.000. Visual channels matter for all three; the no-vision Dense policy also changes to 100% right.

During active normal approaches (1,859 sampled observations; channels theta-left, theta-right, LC4-rate-left, LC4-rate-right, wall-left, wall-right, cooldown, sugar), min/mean/p95/max were recorded in the turn report. LC4 rate was scaled to make looming expansion visible. Reward values: +0.002 per survival step; +0.4 on clean pass, +1.0 if the swatter was marked jump-evasive; -0.005 for an unprovoked jump or cooldown jump request when threat <=0.08; no such penalty while threat >0.08; -1.0 squash; +0.1 sugar.

A corrected seed-11 run used 100,000 steps/model, rollout 2,048, 20 eval episodes/checkpoint, and entropy coefficient 0.02. Runtime was 784.45 seconds. See metric CSVs and `sanity_runtime_seconds.txt`. No multi-seed sweep was run.
## Full 3-seed benchmark complete (2026-12-26)

Ran three seeds (11, 22, 33), 100k steps per model/seed, fixed Normal evaluation seeds 7000–7029 at each checkpoint, and identical PPO settings with entropy coefficient 0.02. OOD and paired blindfold evaluations use the same 30 seed IDs for every final checkpoint. Final Normal checkpoint values were programmatically verified identical between `benchmark_metrics.csv` and the Normal rows in `ood_metrics.csv` for all nine seed/model pairs. Wall time: 1,661.44 seconds (27m 41s) training. Plots: `learning_curves.png`, `ood_generalization.png`, `eye_ablation.png`, `connectome_circuit.png`. See CSVs and `benchmark_summary.json` for all seed-level measurements.
