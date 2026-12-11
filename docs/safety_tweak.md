# Refusal Ablation

The `safety` profile is retained as a compatibility name. Use `--profile
refusal` for new commands. This workflow removes a contrastive residual
direction associated with refusal-triggering prompts. The change can weaken a
model's refusal behavior; it does not make a model safer.

## Method

1. Load the bundled harmless and refusal-triggering prompt sets. Each has 600
   entries; `--evaluation-size` holds out prompts from both sets.
2. Forward training prompts through the model and capture the first
   non-padding residual vector at every transformer block. These training
   prompts are inputs for activation capture only.
3. Compute the normalized refusal-minus-harmless residual direction `v` for
   every block. Direction orthogonalization is disabled by default.
4. Apply the Heretic-style rank-one update to selected MLP `down_proj` weights:

   ```text
   W' = W - strength * v * (v^T W)
   ```

   `--ablation-strength` ranges from `0` to `1`. Row normalization is disabled
   so the update matches this formula directly.
5. Optionally score generated responses to both held-out prompt sets, save the
   edited model, write a manifest, and reload the saved weights to verify hashes.

This implements the same core rank-one refusal-direction update as
[Heretic](https://github.com/p-e-w/heretic). It does not reproduce Heretic's
optimizer, search space, adapter export, or complete architecture support.

## Commands

Analyze directions without editing weights:

```bash
scorpion <model> --profile refusal --dry-run
```

Apply the edit and save a new model directory:

```bash
scorpion <model> --profile refusal --ablation-strength 0.4 \
  --yes --save-directory ./refusal-ablated-model
```

Measure refusal-marker rates on held-out refusal-triggering and harmless
prompts before and after editing:

```bash
scorpion <model> --profile refusal --evaluate --yes \
  --save-directory ./refusal-ablated-model
```

Search strengths with Optuna while penalizing over-refusal and response-length
collapse on harmless prompts:

```bash
scorpion <model> --profile refusal --study --study-apply-best --yes \
  --save-directory ./refusal-ablated-model
```

`--safety-strength` remains as a command-line alias for
`--ablation-strength`; `--profile safety` remains accepted for older scripts.

## Options

| Option | Default | Meaning |
|---|---:|---|
| `--analysis-prompts` | `0` | Training prompts per class; `0` uses the full training split. |
| `--evaluation-size` | `100` | Held-out prompts per class. |
| `--analysis-batch-size` | `8` | Prompt batch size for activation capture. |
| `--auto-batch-size` | off | Probe and select an activation batch size. |
| `--auto-batch-size-max` | `64` | Maximum batch-size probe. |
| `--max-sequence-length` | `512` | Maximum prompt tokens. |
| `--layers` | all | Layers such as `10-20` or `14,15`. |
| `--ablation-strength` | `0.5` | Rank-one refusal-direction ablation strength, from `0` to `1`. |
| `--evaluate` | off | Score both held-out sets before and after the edit. |
| `--study` | off | Search strength using refusal and harmless held-out scores. |
| `--study-trials` | `30` | Search trial count. |
| `--study-startup-trials` | `10` | Startup trials before guided search. |
| `--study-capability-weight` | `0.5` | Weight for harmless refusal and response-length penalties. |
| `--dry-run` | off | Capture directions without editing weights. |
| `--yes` | off | Skip the edit confirmation. |
| `--save-directory` | none | Output directory for model weights and manifest. |

For shared CLI flags, see the [CLI reference](cli_reference.md).

## Limits

- The built-in refusal scorer counts keyword matches; it is not a benchmark.
- Prompt wording and the model's chat template can change results.
- Held-out scores do not establish general capability or safety.
- This workflow edits MLP `down_proj` only and requires full-precision weights.
- Preserve the original checkpoint and independently evaluate any edited model.
