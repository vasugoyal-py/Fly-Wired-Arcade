# Fly-Wired Arcade

[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Play_in_Browser-249bf0?style=for-the-badge)](https://vasugoyal-py.github.io/Fly-Wired-Arcade/)

**A FlyWire-constrained neural policy learns to dodge looming swatters.**<br>
An end-to-end ML and computational neuroscience project: real FAFB v783 circuit extraction, matched sparse and dense PPO controls, paired visual ablations, a live synchronized Pygame arcade, and an interactive browser demo running the real exported PyTorch weights in JavaScript.

![Fly-Wired Arcade three-model showdown](results/showdown.gif)

## Highlights

- **Real connectome data:** the processed looming/escape subcircuit contains 437 neurons (104 LC4, 210 LPLC2, 109 interneurons, 14 descending neurons including DNp01), 2,992 unique directed pairs, and 39,846 summed synapses. The graph has 98.43% sparsity. Source files and extraction decisions are recorded in [`documents/connectome_provenance.md`](documents/connectome_provenance.md).
- **Matched model capacity:** Fly-Wired and Random-Sparse each have 8,131 active trainable parameters; Dense MLP has 8,139 (within 0.1%). The active count excludes masked-out entries that cannot change. Counting those zeros as parameters would make the sparse models appear far larger without giving them trainable capacity.
- **Biological constraints:** Fly-Wired uses Dale's Law (`ACH` +1; `GABA`/`GLUT` −1) and synapse-count initialization. Random-Sparse matches edge count, sensory input mask, and degree budget.
- **Vision matters in this task:** zeroing LC4/LPLC2 observation channels lowers Fly-Wired mean event dodge rate from 65.5% to 50.2% and mean survival from 261 to 160 steps on paired Normal seeds.
- **A usable arcade:** run three trained checkpoints against synchronized, identically seeded environments and inspect the Fly-Wired sensory/interneuron/descending activity display.

## Benchmark results

Three training seeds (11, 22, 33), 100,000 PPO environment steps per model and seed, and 30 fixed Normal evaluation seeds. Each entry is the mean ± sample SD across the **three training seeds**. Dodge rate is total clean dodges divided by total encounters; jump use is the fraction of evaluated actions that were Jump. Fast and Multi were held-out evaluation conditions.

### Normal

| Model | Return | Event dodge | Squash episodes | Survival steps | Jump actions |
|---|---:|---:|---:|---:|---:|
| Fly-Wired | 0.467 ± 0.409 | 65.5% ± 5.9% | 83.3% ± 11.5% | 260.9 ± 71.1 | 12.7% ± 9.2% |
| Random-Sparse | 0.118 ± 0.227 | 57.4% ± 4.6% | 90.0% ± 3.3% | 188.4 ± 44.4 | 6.3% ± 3.2% |
| Dense MLP | −0.078 ± 0.214 | 55.6% ± 5.0% | 94.4% ± 6.9% | 152.6 ± 14.0 | 1.1% ± 0.8% |

### Fast swatters (OOD)

| Model | Return | Event dodge | Squash episodes | Survival steps | Jump actions |
|---|---:|---:|---:|---:|---:|
| Fly-Wired | 0.168 ± 0.129 | 60.4% ± 2.3% | 91.1% ± 3.8% | 189.2 ± 27.3 | 12.6% ± 9.2% |
| Random-Sparse | 0.063 ± 0.418 | 52.7% ± 14.9% | 92.2% ± 3.8% | 183.4 ± 56.5 | 6.1% ± 2.8% |
| Dense MLP | −0.380 ± 0.444 | 39.5% ± 13.4% | 94.4% ± 6.9% | 132.7 ± 96.2 | 1.7% ± 1.5% |

### Multi-swatter waves (OOD)

| Model | Return | Event dodge | Squash episodes | Survival steps | Jump actions |
|---|---:|---:|---:|---:|---:|
| Fly-Wired | 0.154 ± 0.395 | 58.5% ± 10.1% | 98.9% ± 1.9% | 129.8 ± 37.9 | 19.6% ± 13.1% |
| Random-Sparse | −0.002 ± 0.395 | 53.5% ± 10.8% | 100.0% ± 0.0% | 111.6 ± 37.0 | 11.5% ± 6.4% |
| Dense MLP | −0.049 ± 0.114 | 53.8% ± 0.8% | 100.0% ± 0.0% | 103.8 ± 17.1 | 5.5% ± 4.9% |

### Paired eye ablation

Normal and blindfolded evaluation use the same 30 seed IDs for each checkpoint. Blindfolding sets the four LC4/LPLC2 channels to zero.

| Model | Condition | Return | Event dodge | Squash episodes | Survival steps |
|---|---|---:|---:|---:|---:|
| Fly-Wired | Normal | 0.467 ± 0.409 | 65.5% ± 5.9% | 83.3% ± 11.5% | 260.9 ± 71.1 |
| Fly-Wired | Blindfolded | −0.226 ± 0.291 | 50.2% ± 8.3% | 95.6% ± 3.8% | 159.6 ± 72.6 |
| Random-Sparse | Normal | 0.118 ± 0.227 | 57.4% ± 4.6% | 90.0% ± 3.3% | 188.4 ± 44.4 |
| Random-Sparse | Blindfolded | −0.566 ± 0.009 | 40.8% ± 0.7% | 100.0% ± 0.0% | 79.3 ± 0.4 |
| Dense MLP | Normal | −0.078 ± 0.214 | 55.6% ± 5.0% | 94.4% ± 6.9% | 152.6 ± 14.0 |
| Dense MLP | Blindfolded | −0.571 ± 0.009 | 40.4% ± 0.7% | 100.0% ± 0.0% | 79.1 ± 0.4 |

Across these three seeds Fly-Wired has the strongest mean return, event dodge rate, survival, and jump use, and the lowest squash rate in each scenario. Fast OOD event-dodge variability is lower for Fly-Wired (±2.3 percentage points) than for Random-Sparse (±14.9) or Dense (±13.4). However, **n=3 is small and the ±SD bands overlap on several outcomes**. These results show a promising repeatable mean trend in this run, not conclusive statistical significance or a general claim that biological wiring is superior.

## Plots

![Learning curves](results/learning_curves.png)

![OOD generalization](results/ood_generalization.png)

![Paired eye ablation](results/eye_ablation.png)

![Extracted FlyWire circuit](results/connectome_circuit.png)

## Model and task

The policy receives two-eye looming size and expansion channels (LPLC2/LC4), wall proximity, jump cooldown, and sugar state. The Fly-Wired model applies a fixed sparse circuit mask and runs four internal leaky neural updates per environment step. All three models use the same custom PPO implementation and settings: learning rate 3e−4, rollout 2,048, minibatch 128, four update epochs, γ=0.99, GAE λ=0.95, clip 0.2, entropy coefficient 0.02, value coefficient 0.5, and gradient clip 0.5.

The policy is **stateless across environment steps**: hidden activity is initialized as `h₀ = 0` on each call, while the four recurrent ticks run within that call. The game’s Giant Fiber Jump is modeled as an instantaneous perpendicular displacement from the nearest strike trajectory; the jump arc is not swept for collision. That simplification is shared across all model arms. This is a stylized task with synthetic swatter physics, not a validated animal behavior model.

Circuit extraction applied `syn_count >= 5` per neuropil row before neuropil aggregation. The loader then sums duplicate `(pre, post)` rows; no pairs had mixed transmitter labels (0 MIXED). This ordering can omit pairs whose individually sub-threshold neuropil counts would sum above threshold. The extractor script also needs cleanup/reconstruction for a fully self-contained extraction workflow. Next experiments should include 5–10 training seeds, a Dale-off ablation, cross-step recurrent state, and a documented extraction script.

## Setup and reproduction

Use Python 3.11. From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project used the public FlyWire FAFB v783 release. The original 852 MB connectivity file is deliberately excluded from Git at `data/raw/`. Download it from the [Zenodo record 10676866](https://zenodo.org/records/10676866) into `data/raw/` if you need to reproduce extraction. Public annotations are available in [`flyconnectome/flywire_annotations`](https://github.com/flyconnectome/flywire_annotations), including `Supplemental_file1_neuron_annotations.tsv`. The small processed circuit is included under `data/processed/`.

```powershell
# Train/evaluate (writes checkpoints and result CSVs)
python scripts/train_benchmark.py --steps 100000 --seeds 11 22 33 --eval-every 25000
python scripts/evaluate_ood.py
python scripts/evaluate_baselines.py
python scripts/plot_results.py

# Interactive synchronized arcade (run from repository root)
python scripts/play_arcade.py --seed 11

# Headless loopable GIF export, web asset export, plus tests
python scripts/record_showdown.py
python scripts/export_web_assets.py
pytest
ruff check .
```

The checked-in showdown GIF uses the **seed 11** final checkpoints. Seed 11 was selected by its standardized distance from the across-seed mean profile over the saved model/scenario metrics, rather than by choosing the highest score. Train commands write checkpoints locally; `results/*.pt` stays gitignored.

## References

- Dorkenwald, S. et al. (2024). “Neuronal wiring diagram of an adult brain.” *Nature* 634, 124–132. [doi:10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y)
- Schlegel, P. et al. (2024). “Whole-brain annotation and multi-connectome cell typing of Drosophila.” *Nature* 634, 139–152. [doi:10.1038/s41586-024-07686-5](https://doi.org/10.1038/s41586-024-07686-5)
- Eckstein, N. et al. (2024). “Neurotransmitter classification from electron microscopy images at synaptic resolution.” *Cell* 187, 2574–2594. [doi:10.1016/j.cell.2024.03.016](https://doi.org/10.1016/j.cell.2024.03.016)
- Ache, J. M. et al. (2019). “Neural Basis for Looming Size and Velocity Encoding in the Drosophila Giant Fiber Escape Pathway.” *Current Biology* 29, 1073–1081.e4. [doi:10.1016/j.cub.2019.01.079](https://doi.org/10.1016/j.cub.2019.01.079)
- Lappalainen, J. K. et al. (2024). “Connectome-constrained networks predict neural activity across the fly visual system.” *Nature* 634. [doi:10.1038/s41586-024-07939-3](https://doi.org/10.1038/s41586-024-07939-3)

## Repository map

- `src/fly_wired/`: connectome models, PPO, environment, and arcade viewer.
- `docs/`: static GitHub Pages / Netlify interactive browser demo running real exported PyTorch weights in pure JS.
- `scripts/`: benchmark, evaluation, plot, export, and showcase commands.
- `documents/`: architecture, provenance, and progress notes.
- `data/processed/`: compact extracted circuit files.
- `results/`: reproducible CSV metrics, aggregate plots, and showcase GIF.
