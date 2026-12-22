# Connectome provenance

## Source files

- Connectivity: FlyWire FAFB v783 `proofread_connections_783.feather`, Zenodo record 10676866, https://zenodo.org/records/10676866. File size 852,022,274 bytes; SHA-256 `24F960AE3E7D4F8CD30DB3B62E99FB5179CC3D1E76D8C155BFB441E9737D3FAF`.
- Annotations: `flyconnectome/flywire_annotations`, `supplemental_files/Supplemental_file1_neuron_annotations.tsv`, https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv. Size 31,720,298 bytes.

## Method

Connectivity schema: `pre_pt_root_id`, `post_pt_root_id`, `neuropil`, `syn_count`, and predicted transmitter probability columns (`gaba_avg`, `ach_avg`, `glut_avg`, `oct_avg`, `ser_avg`, `da_avg`). Annotation schema includes root ID, `cell_type`, `side`, and `top_nt`. Sensory cells are annotation rows with exact cell type LC4 or LPLC2. Descending cells are exact DNp01, DNp02, DNp04, DNp06, DNp11, DNa01, or DNa02. Candidate edges use syn_count >= 5. Selected interneurons are non-sensory/non-output roots on a strong sensory-to-interneuron-to-descending path; direct sensory-to-descending edges are also retained. Edges among those selected roots are retained when they are part of these paths.

Edge sign labels use the presynaptic neuron `top_nt`: acetylcholine -> ACH; GABA or glutamate -> inhibitory; other/missing -> modulatory/unknown. This is a coarse cell-level predicted transmitter label, not a measured sign for each individual synapse.

## Extracted statistics

See `data/processed/stats.json` for counts and cell-type/side breakdown. The current circuit contains real annotated bilateral cells and is not fabricated. Note that the annotation contains 210 LPLC2 cells; all exact cell-type matches are included.

## References

Dorkenwald et al. (2024), *Neuronal wiring diagram of an adult brain*, Nature. Schlegel et al. (2024), FlyWire cell-type annotations. Eckstein et al. (2024), FlyWire connectome/proofreading analyses.
