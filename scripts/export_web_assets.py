"""Export real trained PyTorch checkpoints and verified CSV results for the static web app."""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fly_wired.connectome.baselines import (
    DenseMLPPolicy,
    RandomSparsePolicy,
    active_trainable_params,
)
from fly_wired.connectome.circuit import load_circuit
from fly_wired.models.bio_net import FlyWiredPolicy

SEEDS = (11, 22, 33)
DOCS_ASSETS = ROOT / "docs" / "assets"
PLOTS_TO_COPY = (
    "learning_curves.png",
    "ood_generalization.png",
    "eye_ablation.png",
    "connectome_circuit.png",
    "showdown.gif",
)


def _r(arr: np.ndarray | torch.Tensor, digits: int = 7) -> list:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    if arr.ndim == 1:
        return [round(float(x), digits) for x in arr]
    return [[round(float(x), digits) for x in row] for row in arr]


def _export_sparse(model: FlyWiredPolicy, active_params: int, sparsity_pct: float) -> dict:
    input_nodes = model.input_nodes.detach().cpu().numpy().astype(int)
    w_in_full = model.w_in.weight.detach().cpu().numpy()  # (n, obs_dim)
    w_in_rows = w_in_full[input_nodes]  # (len(input_nodes), obs_dim)
    eff_w = model.effective_edge_weights().detach().cpu().numpy()
    return {
        "type": "sparse_recurrent",
        "n_neurons": int(model.adj_mask.shape[0]),
        "obs_dim": int(w_in_full.shape[1]),
        "action_dim": int(model.actor.out_features),
        "ticks": int(model.ticks),
        "dale": bool(model.dale),
        "active_params": int(active_params),
        "n_edges": int(model.edge_target.numel()),
        "sparsity_pct": round(float(sparsity_pct), 4),
        "input_nodes": input_nodes.tolist(),
        "w_in_rows": _r(w_in_rows),
        "edge_target": model.edge_target.detach().cpu().numpy().astype(int).tolist(),
        "edge_source": model.edge_source.detach().cpu().numpy().astype(int).tolist(),
        "edge_weight": _r(eff_w),
        "bias": _r(model.bias),
        "actor_w": _r(model.actor.weight),
        "actor_b": _r(model.actor.bias),
    }


def _export_dense(model: DenseMLPPolicy, active_params: int) -> dict:
    fc1 = model.net[0]
    fc2 = model.net[2]
    return {
        "type": "dense_mlp",
        "obs_dim": int(fc1.in_features),
        "width": int(model.width),
        "action_dim": int(model.actor.out_features),
        "active_params": int(active_params),
        "n_edges": 0,
        "sparsity_pct": 0.0,
        "fc1_w": _r(fc1.weight),
        "fc1_b": _r(fc1.bias),
        "fc2_w": _r(fc2.weight),
        "fc2_b": _r(fc2.bias),
        "actor_w": _r(model.actor.weight),
        "actor_b": _r(model.actor.bias),
    }


def _build_reference_parity_samples(c, models_by_seed: dict) -> list[dict]:
    rng = np.random.default_rng(2025)
    # Mix deterministic structured looming observations and random samples in [0, 1].
    obs_list = [
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.19, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.25, 0.0, 0.85, 0.0, 0.4, 0.5, 0.3], dtype=np.float32),
        np.array([0.35, 0.12, 0.65, 0.40, 0.9, 0.0, 0.0, 0.8], dtype=np.float32),
    ]
    for _ in range(4):
        obs_list.append(rng.uniform(0.0, 1.0, size=(8,)).astype(np.float32))

    samples = []
    for obs in obs_list:
        t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        entry = {"obs": [float(x) for x in obs], "logits": {}}
        for seed, ms in models_by_seed.items():
            entry["logits"][str(seed)] = {}
            for name, m in ms.items():
                with torch.no_grad():
                    logits, _, _ = m(t)
                entry["logits"][str(seed)][name] = [float(x) for x in logits.reshape(-1)]
        samples.append(entry)
    return samples


def _mean_std(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(np.mean(arr)), "std": std}


def _export_results_summary(c) -> dict:
    summary_path = ROOT / "results" / "benchmark_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    ood_df = pd.read_csv(ROOT / "results" / "ood_metrics.csv")
    eye_df = pd.read_csv(ROOT / "results" / "eye_ablation_metrics.csv")
    audit_df = pd.read_csv(ROOT / "results" / "parameter_audit.csv")
    base_df = pd.read_csv(ROOT / "results" / "baseline_metrics.csv")

    ood_df["jump_pct"] = ood_df["action_pct"].apply(lambda s: 100.0 * json.loads(s)[3])

    ood_tables: dict[str, dict[str, dict]] = {}
    for scenario in ("normal", "fast", "multi"):
        ood_tables[scenario] = {}
        for model in ("fly_wired", "random_sparse", "dense"):
            sub = ood_df[(ood_df["scenario"] == scenario) & (ood_df["model"] == model)]
            ood_tables[scenario][model] = {
                "return": _mean_std(sub["return"].tolist()),
                "dodge_rate": _mean_std(sub["dodge_rate"].tolist()),
                "squash_rate": _mean_std(sub["squash_rate"].tolist()),
                "survival": _mean_std(sub["survival"].tolist()),
                "encounters": _mean_std(sub["encounters"].tolist()),
                "jump_pct": _mean_std(sub["jump_pct"].tolist()),
            }

    eye_tables: dict[str, dict[str, dict]] = {}
    for model in ("fly_wired", "random_sparse", "dense"):
        eye_tables[model] = {}
        for cond in ("normal", "blindfolded"):
            sub = eye_df[(eye_df["model"] == model) & (eye_df["condition"] == cond)]
            eye_tables[model][cond] = {
                "return": _mean_std(sub["return"].tolist()),
                "dodge_rate": _mean_std(sub["dodge_rate"].tolist()),
                "squash_rate": _mean_std(sub["squash_rate"].tolist()),
                "survival": _mean_std(sub["survival"].tolist()),
            }

    param_audit = {}
    for model in ("fly_wired", "random_sparse", "dense"):
        row = audit_df[audit_df["model"] == model].iloc[0]
        param_audit[model] = {
            "raw_tensor_elements": int(row["raw_tensor_elements"]),
            "active_trainable_params": int(row["active_trainable_params"]),
            "topology_edges": int(row["topology_edges"]),
            "topology_sparsity": float(row["topology_sparsity"]),
        }

    stats_path = ROOT / "data" / "processed" / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    baselines: dict[str, dict[str, dict]] = {}
    for scenario in ("normal", "fast", "multi"):
        baselines[scenario] = {}
        sub = base_df[base_df["scenario"] == scenario]
        for row in sub.itertuples():
            baselines[scenario][row.model] = {
                "return": float(row._3),
                "dodge_rate": float(row.dodge_rate),
                "squash_rate": float(row.squash_rate),
                "survival": float(row.survival),
                "encounters": float(row.encounters),
            }

    roles = c.neurons["role"].value_counts().to_dict()
    cell_counts = c.neurons["cell_type"].value_counts().to_dict()
    total_synapses = int(c.edges["syn_count"].sum())
    return {
        "steps_per_arm_seed": int(summary["steps_per_arm_seed"]),
        "seeds": [int(s) for s in summary["seeds"]],
        "n_eval_seeds": len(summary["normal_eval_seeds"]),
        "eval_seed_range": [
            int(min(summary["normal_eval_seeds"])),
            int(max(summary["normal_eval_seeds"])),
        ],
        "ppo": summary["ppo"],
        "circuit": {
            "n_neurons": int(c.n_neurons),
            "n_edges": int(c.n_edges),
            "total_synapses": total_synapses,
            "sparsity_pct": round(100.0 * (1.0 - c.n_edges / float(c.n_neurons * c.n_neurons)), 2),
            "roles": {k: int(v) for k, v in roles.items()},
            "lc4_count": int(cell_counts.get("LC4", 0)),
            "lplc2_count": int(cell_counts.get("LPLC2", 0)),
            "interneuron_count": int(roles.get("interneuron", 0)),
            "descending_count": int(roles.get("descending", 0)),
            "raw_stats": stats,
        },
        "parameter_audit": param_audit,
        "ood": ood_tables,
        "eye_ablation": eye_tables,
        "baselines": baselines,
    }


def _check_js_parity(weights_path: Path, parity_samples: list[dict]) -> float:
    """Verify pure JavaScript forward pass matches PyTorch logits when Node is available."""
    import subprocess

    node_exe = shutil.which("node")
    if not node_exe:
        print("WARN: node not found, skipping JS parity check")
        return math.nan

    js_script = r"""
const fs = require('fs');
const payload = JSON.parse(fs.readFileSync(process.argv[1], 'utf8'));
const weights = payload.weights;
const samples = payload.samples;

function softplus(x) { return x > 20 ? x : Math.log1p(Math.exp(x)); }

function forwardSparse(m, obs) {
  const n = m.n_neurons;
  const win = new Float64Array(n);
  for (let r = 0; r < m.input_nodes.length; r++) {
    const node = m.input_nodes[r];
    const row = m.w_in_rows[r];
    let s = 0;
    for (let j = 0; j < obs.length; j++) s += row[j] * obs[j];
    win[node] = s;
  }
  const h = new Float64Array(n);
  const next = new Float64Array(n);
  const rec = new Float64Array(n);
  const eT = m.edge_target, eS = m.edge_source, eW = m.edge_weight;
  for (let t = 0; t < m.ticks; t++) {
    rec.fill(0);
    for (let e = 0; e < eW.length; e++) {
      rec[eT[e]] += eW[e] * h[eS[e]];
    }
    for (let i = 0; i < n; i++) {
      next[i] = 0.75 * h[i] + 0.25 * Math.tanh(rec[i] + win[i] + m.bias[i]);
    }
    h.set(next);
  }
  const logits = new Array(m.action_dim);
  for (let a = 0; a < m.action_dim; a++) {
    const row = m.actor_w[a];
    let s = m.actor_b[a];
    for (let i = 0; i < n; i++) s += row[i] * h[i];
    logits[a] = s;
  }
  return logits;
}

function forwardDense(m, obs) {
  const w = m.width;
  const h1 = new Float64Array(w);
  for (let i = 0; i < w; i++) {
    const row = m.fc1_w[i];
    let s = m.fc1_b[i];
    for (let j = 0; j < obs.length; j++) s += row[j] * obs[j];
    h1[i] = Math.tanh(s);
  }
  const h2 = new Float64Array(w);
  for (let i = 0; i < w; i++) {
    const row = m.fc2_w[i];
    let s = m.fc2_b[i];
    for (let j = 0; j < w; j++) s += row[j] * h1[j];
    h2[i] = Math.tanh(s);
  }
  const logits = new Array(m.action_dim);
  for (let a = 0; a < m.action_dim; a++) {
    const row = m.actor_w[a];
    let s = m.actor_b[a];
    for (let i = 0; i < w; i++) s += row[i] * h2[i];
    logits[a] = s;
  }
  return logits;
}

let maxDiff = 0;
let count = 0;
for (const sample of samples) {
  for (const seed of Object.keys(weights.seeds)) {
    const models = weights.seeds[seed];
    for (const name of ['fly_wired', 'random_sparse', 'dense']) {
      const m = models[name];
      const out = m.type === 'dense_mlp' ? forwardDense(m, sample.obs) : forwardSparse(m, sample.obs);
      const ref = sample.logits[seed][name];
      for (let a = 0; a < out.length; a++) {
        const d = Math.abs(out[a] - ref[a]);
        if (d > maxDiff) maxDiff = d;
        count++;
      }
    }
  }
}
console.log(JSON.stringify({ max_abs_diff: maxDiff, checked_values: count }));
"""
    tmp_json = DOCS_ASSETS / "_parity_tmp.json"
    weights = json.loads(weights_path.read_text(encoding="utf-8"))
    tmp_json.write_text(json.dumps({"weights": weights, "samples": parity_samples}), encoding="utf-8")
    try:
        res = subprocess.run(
            [node_exe, "-e", js_script, str(tmp_json)],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        if tmp_json.exists():
            tmp_json.unlink()

    out = json.loads(res.stdout.strip())
    max_diff = float(out["max_abs_diff"])
    print(f"JS vs PyTorch parity: max_abs_diff={max_diff:.3e} across {out['checked_values']} logits")
    if max_diff >= 1e-4:
        raise RuntimeError(f"Parity check failed: {max_diff} >= 1e-4")
    return max_diff


def main():
    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    c = load_circuit(ROOT / "data" / "processed")
    sparsity_pct = 100.0 * (1.0 - c.n_edges / float(c.n_neurons * c.n_neurons))
    dense_target = active_trainable_params(FlyWiredPolicy(c, dale=True))

    n_df = c.neurons
    dn_priority = [int(i) for i in c.output_groups["DNp01"]] + [
        int(i) for k in ("DNa01", "DNa02", "other_dn") for i in c.output_groups[k]
    ]
    brain_groups = {
        "LPLC2_L": [int(i) for i in c.input_groups["LPLC2_left"]],
        "LPLC2_R": [int(i) for i in c.input_groups["LPLC2_right"]],
        "LC4_L": [int(i) for i in c.input_groups["LC4_left"]],
        "LC4_R": [int(i) for i in c.input_groups["LC4_right"]],
        "interneurons": [int(i) for i in np.flatnonzero(n_df.role.to_numpy() == "interneuron")],
        "dn_all": dn_priority,
        "dn_p01": [int(i) for i in c.output_groups["DNp01"]],
    }

    export = {
        "schema_version": 1,
        "default_seed": 11,
        "brain_groups": brain_groups,
        "seeds": {},
    }
    models_by_seed = {}

    for seed in SEEDS:
        seed_models = {}
        seed_export = {}
        for name in ("fly_wired", "random_sparse", "dense"):
            if name == "fly_wired":
                m = FlyWiredPolicy(c, dale=True)
            elif name == "random_sparse":
                m = RandomSparsePolicy(c, seed=seed)
            else:
                m = DenseMLPPolicy(dense_target)
            ckpt = ROOT / "results" / f"{name}_seed{seed}_final.pt"
            m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            m.eval()
            seed_models[name] = m
            act_p = int(active_trainable_params(m))
            if name == "dense":
                seed_export[name] = _export_dense(m, act_p)
            else:
                seed_export[name] = _export_sparse(m, act_p, sparsity_pct)
        models_by_seed[seed] = seed_models
        export["seeds"][str(seed)] = seed_export

    weights_path = DOCS_ASSETS / "weights.json"
    weights_path.write_text(json.dumps(export, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {weights_path} ({weights_path.stat().st_size:,} bytes)")

    parity_samples = _build_reference_parity_samples(c, models_by_seed)
    max_diff = _check_js_parity(weights_path, parity_samples)

    results_summary = _export_results_summary(c)
    results_summary["js_parity_max_abs_diff"] = max_diff
    summary_out = DOCS_ASSETS / "results_summary.json"
    summary_out.write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
    print(f"Wrote {summary_out} ({summary_out.stat().st_size:,} bytes)")

    for fname in PLOTS_TO_COPY:
        src = ROOT / "results" / fname
        if src.exists():
            dst = DOCS_ASSETS / fname
            shutil.copy2(src, dst)
            print(f"Copied {fname} ({dst.stat().st_size:,} bytes)")
        else:
            print(f"WARN: missing {src}")

    total_bytes = sum(p.stat().st_size for p in DOCS_ASSETS.iterdir() if p.is_file())
    print(f"Total docs/assets size: {total_bytes:,} bytes ({total_bytes / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
