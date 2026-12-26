"""Verify exported web weights match PyTorch logits and results JSON is consistent."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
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


def test_web_assets_exist_and_baselines_valid():
    assets = ROOT / "docs" / "assets"
    assert (assets / "weights.json").exists()
    assert (assets / "results_summary.json").exists()
    assert (assets / "showdown.gif").exists()

    summary = json.loads((assets / "results_summary.json").read_text(encoding="utf-8"))
    assert summary["circuit"]["n_neurons"] == 437
    assert summary["circuit"]["n_edges"] == 2992
    # Check baseline return values match baseline_metrics.csv (not row index).
    assert summary["baselines"]["normal"]["heuristic"]["return"] == pytest.approx(0.4214, abs=1e-3)
    assert summary["baselines"]["normal"]["cruise"]["return"] == pytest.approx(-0.7409, abs=1e-3)
    assert summary["ood"]["normal"]["fly_wired"]["dodge_rate"]["mean"] == pytest.approx(
        0.6552, abs=1e-3
    )


def test_arena_no_unicode_question_mark_placeholders():
    arena_src = (ROOT / "src" / "fly_wired" / "arcade" / "arena.py").read_text(encoding="utf-8")
    assert "  ?  " not in arena_src
    assert "? interneurons" not in arena_src
    # Keep UI text strictly ASCII for Pygame's default font.
    arena_src.encode("ascii")


def test_exported_weights_js_pytorch_parity(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")

    weights_path = ROOT / "docs" / "assets" / "weights.json"
    weights = json.loads(weights_path.read_text(encoding="utf-8"))
    c = load_circuit(ROOT / "data" / "processed")
    dense_target = active_trainable_params(FlyWiredPolicy(c, dale=True))

    obs_batch = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.19, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0, 0.0],
            [0.25, 0.14, 0.72, 0.35, 0.6, 0.1, 0.4, 0.5],
        ],
        dtype=np.float32,
    )

    refs = {}
    for seed in (11, 22, 33):
        refs[str(seed)] = {}
        for name in ("fly_wired", "random_sparse", "dense"):
            m = (
                FlyWiredPolicy(c, dale=True)
                if name == "fly_wired"
                else RandomSparsePolicy(c, seed=seed)
                if name == "random_sparse"
                else DenseMLPPolicy(dense_target)
            )
            ckpt = ROOT / "results" / f"{name}_seed{seed}_final.pt"
            if not ckpt.exists():
                pytest.skip(f"Missing local checkpoint {ckpt}")
            m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            m.eval()
            with torch.no_grad():
                logits, _, _ = m(torch.as_tensor(obs_batch))
            refs[str(seed)][name] = logits.numpy().tolist()

    payload_path = tmp_path / "parity.json"
    payload_path.write_text(
        json.dumps({"weights": weights, "obs": obs_batch.tolist(), "refs": refs}),
        encoding="utf-8",
    )

    js = r"""
const fs = require('fs');
const vm = require('vm');
const appSrc = fs.readFileSync(process.argv[1], 'utf8');
// Extract only pure forward functions without executing init().
const cut = appSrc.indexOf('// Exact port of FlySwatterEnv');
const sandbox = { Math, Float64Array, Array, console };
vm.createContext(sandbox);
vm.runInContext(appSrc.slice(0, cut), sandbox);
const data = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
let maxDiff = 0;
for (const seed of Object.keys(data.refs)) {
  for (const name of Object.keys(data.refs[seed])) {
    const model = data.weights.seeds[seed][name];
    for (let i = 0; i < data.obs.length; i++) {
      const out = sandbox.forwardPolicy(model, data.obs[i]).logits;
      const ref = data.refs[seed][name][i];
      for (let a = 0; a < out.length; a++) {
        const d = Math.abs(out[a] - ref[a]);
        if (d > maxDiff) maxDiff = d;
      }
    }
  }
}
console.log(JSON.stringify({ maxDiff }));
"""
    res = subprocess.run(
        [node, "-e", js, str(ROOT / "docs" / "app.js"), str(payload_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    max_diff = json.loads(res.stdout.strip())["maxDiff"]
    assert max_diff < 1e-4, f"JS vs PyTorch logit diff too large: {max_diff}"
