# Methods and implementation limits

This page describes Scorpion 0.1.0 as implemented. Activation contrasts are
screening measurements, not causal evidence. The built-in response scorer is a
keyword heuristic and is not a validated capability or safety benchmark.

## Activation analysis

The analysis workflow registers pre-hooks on each recognized MLP
`down_proj`. For every prompt it aggregates token-level means and variances of
the projection input. Given two groups, Scorpion ranks neuron `i` with Cohen's
*d*:

```text
d[i] = (mean_b[i] - mean_a[i]) /
       sqrt((var_a[i] + var_b[i]) / 2 + epsilon)
```

Scores can be affected by prompt wording, tokenization, templates, sequence
length, and dataset composition. They do not prove that a neuron causes a
behavior. Attention-head analysis, causal tracing, and logit-lens analysis are
not implemented.

## Custom and Identity neuron edits

The Custom workflow applies the requested scale to an MLP projection vector:

```text
scale = clamp(1 + delta, 0, max_scale)
```

For the supported matrix convention, `down_proj` neuron `i` is column `i`;
`up_proj` and `gate_proj` neuron `i` are row `i`. Identity ranks contrastive
activation statistics and turns selected scores into a neuron plan. It does
not establish that those neurons encode identity, and it cannot guarantee a
model will answer identity questions consistently.

## Refusal-direction ablation

For each transformer block, the workflow captures the first non-padding
residual vector for harmless prompts and refusal-triggering prompts. It forms a
refusal-minus-harmless contrast and normalizes the result to unit vector `v`.
Direction orthogonalization and row normalization are disabled, matching the
base rank-one update used by Heretic. The edit is:

```text
W' = W - strength * v * (v^T W)
```

`W` is the MLP `down_proj` matrix. This is Heretic's rank-one refusal-direction
ablation formula, applied directly to dense weights. At strength `1`, the
component of `W` in direction `v` is removed; lower strengths scale that
component down proportionally. This does not reproduce Heretic's optimizer,
search space, adapter export, or every architecture path.

Refusal-triggering training prompts are used only for activation capture.
`--evaluate` and `--study` also generate from both held-out prompt classes to
measure heuristic refusal-marker rates before and after editing. The scorer is
keyword based and does not measure correctness, helpfulness, or safety.

## Persistence and reproducibility

Saved checkpoints include `scorpion_manifest.json` with the model identifier,
workflow, edit settings, tensor hashes, and per-layer results. The save path is
reloaded to verify edited tensors. Record the exact model revision, source
prompt data, full command, Python and library versions, device, and output
hashes when publishing a run.

See [architecture support](architecture_support.md), the
[prompt-data notes](prompt_datasets.md), and the workflow guides.
