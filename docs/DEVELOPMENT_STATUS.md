# Development status

Scorpion 0.1.0 is an early research implementation for local neuron-level
editing of language-model weights. This page summarizes available workflows and
their practical limits; it is not a model compatibility guarantee.

## Available workflows

- Interactive CMD dashboard and command-line interface.
- Custom neuron plans for MLP `down_proj`, `up_proj`, `gate_proj`, or all three.
- Contrastive activation analysis for Refusal Ablation and Identity workflows.
- Rank-one refusal-direction ablation on MLP `down_proj` weights.
- Model saving, JSON edit manifests, saved-weight verification, and optional
  PEFT-format LoRA adapter export for neuron-plan workflows.
- Optional response scoring and parameter search, with limits described in the
  workflow documentation.

## Compatibility limits

- The loader recognizes common Hugging Face transformer layouts, but name
  recognition alone does not establish checkpoint compatibility.
- Quantized weights and GPT-2-style `Conv1D` MLP projections are unsupported.
- Full-precision weights and enough host or GPU memory to load and save the
  complete checkpoint are required.
- Model behavior, capability preservation, and output quality depend on the
  checkpoint, prompts, hardware, and selected edit settings.

Review [architecture support](architecture_support.md) and the workflow guides
before applying an edit. Make a separate backup of the source checkpoint and
inspect the generated manifest and saved weights after each run.
