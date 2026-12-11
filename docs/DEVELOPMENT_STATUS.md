# Development and validation status

Scorpion 0.1.0 is a working local implementation with automated tests for its
core editing paths. This status page records the evidence available for this
checkout; it does not claim broad model compatibility or release readiness.

## Implemented

- CMD-compatible interactive terminal dashboard and command-line interface.
- Custom neuron plans for MLP `down_proj`, `up_proj`, `gate_proj`, or all three.
- Contrastive activation analysis for Refusal Ablation and Identity workflows.
- Heretic-style refusal-direction ablation on MLP `down_proj` weights.
- Model saving, JSON edit manifests, saved-weight verification, and optional
  PEFT-format LoRA adapter export for neuron-plan workflows.
- Optional response scoring and parameter search with the documented limits.

## Verified locally

The automated suite creates a tiny Llama-compatible model in the test process.
It exercises prompt splitting, activation capture, plan validation, direct
weight edits, saving and reloading, manifests, adapter factor construction,
and held-out refusal and harmless evaluation. The latest local run passed 134
tests after the Refusal Ablation update, including checks for the negative
rank-one update and strength-one projection removal. This does not establish
compatibility with every Hugging Face architecture or edit quality on a
production model. See the
[local validation record](validation/local.md) and [AWS validation status](validation/aws.md).

## Not yet verified

- Real-world model families beyond the local tiny test fixture.
- GPU, multi-GPU, remote-code, and very large checkpoint behavior.
- PEFT loading of exported adapters in an external application.
- AWS-hosted model runs and their resource requirements.
- Behavioral quality, general capability preservation, and broad identity
  consistency on independent benchmarks.
- Ruff style linting; the Ruff package is not installed in the current
  environment.
- A completed security scan with a saved discovery manifest.

## Release checks

Before publishing a stable release, run the documented workflows on the
declared supported model set, save all artifacts and logs, review licenses and
dataset provenance, and publish reproducible before/after evaluations. Never
turn a model-family name recognized by the loader into a compatibility claim
without a recorded run.
