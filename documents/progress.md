# Project progress

## Phases 0–1 — Environment and real circuit

Python 3.11 virtual environment and the project dependencies were installed. CUDA was unavailable in the setup environment. The public FlyWire FAFB v783 connectivity and neuron annotation releases were used; raw downloads remain outside Git in `data/raw/`. The processed circuit has 437 neurons, 2,992 unique directed edges, and 39,846 summed synapses. `syn_count >= 5` was applied per neuropil row during initial extraction, before the loader sums duplicate neuron pairs. The loader found 0 mixed transmitter pairs.

## Phases 2–3 — Policies and environment

Implemented the Dale-constrained sparse Fly-Wired policy, a degree-budget-matched random sparse control, an active-parameter-matched Dense MLP, and the Fly Swatter Gymnasium environment. Fly-Wired and Random-Sparse each expose 8,131 active trainable parameters; Dense MLP exposes 8,139. Masked-out matrix positions are excluded from active parameter counts. The environment check and model tests passed during development.

Known task simplification: policy hidden state starts at `h_0 = 0` on each environment step, with four recurrent internal ticks and no state carried across steps. Jump is modeled as an instantaneous displacement perpendicular to the nearest swatter trajectory; its takeoff arc is not included in swept collision detection. This mechanics rule is shared by all arms.

## Phase 4 — Matched benchmark complete

Three training seeds (11, 22, 33), three model arms, and 100,000 steps per arm/seed were evaluated with the same PPO settings. Normal checkpoint and OOD Normal scores were verified to match exactly on the shared 30 evaluation seed IDs. Fast and Multi evaluation use the final checkpoints. Aggregate and seed-level results are in `results/benchmark_metrics.csv`, `results/learning_curve_metrics.csv`, `results/ood_metrics.csv`, `results/eye_ablation_metrics.csv`, `results/parameter_audit.csv`, and `results/benchmark_summary.json`. Reported SD is across three training seeds; overlapping SD bands are not treated as evidence of statistical significance.

## Phase 5 — Arcade and project handoff

Added the synchronized resizable Pygame viewer, live Fly-Wired activity display, keyboard controls, and a headless GIF renderer. `results/showdown.gif` uses seed 11 selected by the renderer's standardized distance-to-mean profile rule across saved model/scenario metrics. The README embeds the GIF and charts, reproduces aggregate CSV values, documents limitations, and gives setup, training, evaluation, arcade, and GIF commands. A headless renderer smoke test is included in `tests/test_arcade_headless.py`.

## Phase 6 — Visual polish, interactive web demo, and deployment

Fixed the Pygame default-font `?` placeholder glyphs by replacing all UI strings with clean ASCII (`|`, `->`, `-`) and upgraded the live brain activity panel to show 14 individual neuron bars per group with calibrated per-layer scaling, peak-hold markers, baseline grid, and exact raw `|h|` / drive readouts (plus a `GF JUMP!` flash on Giant Fiber jumps). Balanced the Random-Sparse and Dense MLP panels with live 4-action softmax probability bars. Re-recorded `results/showdown.gif` (12.0s, 7.07 MB, `1080x630`, 64 colors).

Built the zero-build static web app in `docs/` (`index.html`, `styles.css`, `app.js`, `assets/`) via `scripts/export_web_assets.py`. All three trained checkpoints (seeds 11, 22, 33) are exported directly from PyTorch to `docs/assets/weights.json` (0.83 MB) and execute live in pure JavaScript with verified numerical parity (`max_abs_diff = 3.921e-07` across 288 logits, verified by `tests/test_web_parity.py`). Added interactive click-to-launch aimed swatters, Blindfold and Sugar toggles, scenario/seed switchers, and CSV-backed scientific tables/plots. Added `.github/workflows/pages.yml` and `docs/.nojekyll` for GitHub Pages deployment (also drag-and-drop compatible with Netlify).
