# AWS model validation

## Current state

**Pending.** A read-only SSH preflight on 2026-12-11 timed out on port 22.
No files were uploaded, no Hugging Face checkpoint was downloaded, and no
Scorpion command was run on that host.

Do not treat local fixture tests as a substitute for this model validation.
Record the host's available GPU, VRAM, RAM, disk space, operating system, and
Python version before selecting a checkpoint. Keep any credentials out of the
repository and logs.

## Required run record

For each model, record its Hugging Face ID and immutable revision, tokenizer,
dtype, device map, GPU details, exact commands, exit codes, and output hashes.
Run the harmless smoke-generation check before and after editing. Save each
workflow output to a new directory and verify its Scorpion manifest and saved
weights.

Run and record these workflows independently:

1. **Custom Tweak:** apply one harmless neuron edit, save the model, reload it,
   verify the edited tensor hash, and generate a harmless response.
2. **Refusal Ablation:** capture the configured prompt activations, apply the
   Heretic-style negative rank-one update, save and verify the directional
   manifest, and record before/after refusal-triggering and harmless held-out
   refusal rates.
3. **Identity Tweak:** use explicit target identity values, edit the selected
   neuron plan, save and verify the manifest, and evaluate the held-out
   identity and unrelated harmless prompts.

The release gate remains open until those records and independent behavioral
results are available. A successful file save alone does not show that the
behavioral goal was achieved.
