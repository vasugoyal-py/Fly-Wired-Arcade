"""Load and validate the extracted FlyWire circuit."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Circuit:
    neurons: pd.DataFrame
    edges: pd.DataFrame
    adjacency: np.ndarray  # target, source
    synapse_counts: np.ndarray
    signs: np.ndarray
    input_groups: dict[str, np.ndarray]
    output_groups: dict[str, np.ndarray]

    @property
    def n_neurons(self) -> int:
        return len(self.neurons)

    @property
    def n_edges(self) -> int:
        return int(self.adjacency.sum())


def load_circuit(directory: str | Path) -> Circuit:
    directory = Path(directory)
    neurons = pd.read_csv(directory / "neurons.csv")
    edges = pd.read_csv(directory / "edges.csv")
    if neurons.root_id.duplicated().any():
        raise ValueError("Neuron root IDs must be unique")
    # Aggregate repeated neuropil rows before constructing topology/weights.
    edges["nt_sign"] = edges.nt_type.map({"ACH": 1, "INHIBITORY": -1}).fillna(0).astype(int)
    grouped = edges.groupby(["pre_pt_root_id", "post_pt_root_id"], as_index=False).agg(
        syn_count=("syn_count", "sum"), nt_sign=("nt_sign", lambda x: int(x.iloc[0]) if x.nunique() == 1 else 0),
        nt_type=("nt_type", lambda x: x.iloc[0] if x.nunique() == 1 else "MIXED"),
    )
    edges = grouped
    ids = {int(root): i for i, root in enumerate(neurons.root_id)}
    n = len(neurons)
    adjacency = np.zeros((n, n), dtype=np.float32)
    syn = np.zeros((n, n), dtype=np.float32)
    signs = np.zeros((n, n), dtype=np.float32)
    for row in edges.itertuples():
        if int(row.pre_pt_root_id) not in ids or int(row.post_pt_root_id) not in ids:
            raise ValueError("Edge endpoint missing from neuron table")
        src, dst = ids[int(row.pre_pt_root_id)], ids[int(row.post_pt_root_id)]
        adjacency[dst, src] = 1
        syn[dst, src] = float(row.syn_count)
        signs[dst, src] = float(row.nt_sign)
    groups = {}
    for cell_type in ("LC4", "LPLC2"):
        for side in ("left", "right"):
            groups[f"{cell_type}_{side}"] = np.flatnonzero((neurons.cell_type == cell_type) & (neurons.side == side))
    output_groups = {}
    for label in ("DNp01", "DNa01", "DNa02", "other_dn"):
        mask = neurons.cell_type.isin(["DNp01"] if label == "DNp01" else [label] if label != "other_dn" else ["DNp02", "DNp04", "DNp06", "DNp11"])
        output_groups[label] = np.flatnonzero(mask & (neurons.role == "descending"))
    return Circuit(neurons, edges, adjacency, syn, signs, groups, output_groups)
