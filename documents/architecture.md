# Architecture

Fly-Wired Arcade will compare a sparse policy derived from published FlyWire FAFB v783 connectivity with matched random-sparse and parameter-matched dense controls. The environment, PPO implementation, observation/action spaces, rewards, training budgets, and seed set must be shared across arms.

## Data flow

Official FlyWire v783 public annotations and connectivity files are recorded under `data/raw/`; reproducible extraction produces compact, provenance-linked files under `data/processed/`. No synthetic connectome data is permitted. The extracted circuit's anatomical cell-type labels, side, synapse counts, and neurotransmitter predictions remain auditable.

## Checkpoints

Phase 0 establishes the environment and acquisition plan. Phase 1 extracts a real circuit and pauses for review. Phase 2 implements the sparse policy and controls. Phase 3 adds the looming-escape environment. Phase 4 trains and evaluates matched benchmarks and pauses for review. Phase 5 builds the arcade presentation.

## Phase 2 policy notes

The extracted adjacency uses target-by-source indexing. The policy applies the mask inside every recurrent weight calculation, so absent connections have zero forward weight and zero gradient. Four sensory channels map LC4/LPLC2 populations by left/right side; the remaining observation channels are available to the input projection. Actor and critic read the full recurrent population, with descending neuron indices exposed in the circuit metadata. The random sparse control preserves each target's in-degree (therefore exact edge count) while rewiring source identities. The dense control searches hidden widths for a total parameter count within five percent of the Fly-Wired model.

## Phase 3 environment notes

The environment emits eight clipped normalized channels: left/right angular size (LPLC2), left/right angular expansion rate (LC4), left/right lateral wall proximity, jump cooldown, and sugar proximity. Threat optics use angular size `2 atan(r/d)` and its time derivative from relative position and velocity. The four actions are cruise, bank left, bank right, and cooldown-limited emergency jump.
