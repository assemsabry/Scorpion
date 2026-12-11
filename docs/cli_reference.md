# CLI reference

## Launch

```text
scorpion [model] [options]
```

`model` is a Hugging Face model ID or a local model directory. Run
`scorpion --help` for the installed version's generated help text.

| Option | Default | Purpose |
|---|---:|---|
| `-h`, `--help` | — | Print help and exit. |
| `--version` | — | Print the installed version and exit. |
| `--ui` | off | Open the interactive terminal dashboard. |
| `--profile {custom,refusal,identity}` | prompt | Select a workflow; `safety` remains an alias for `refusal`. |
| `--config PATH` | `./config.toml` if present | Load TOML defaults; explicit flags win. |

## Custom Tweak

| Option | Default | Purpose |
|---|---:|---|
| `--custom SPEC` | none | Add a neuron specification; repeatable. |
| `--custom-file PATH` | none | Read specifications from a text file. |
| `--from-manifest PATH` | none | Reapply entries from a Scorpion manifest. |
| `--target {down_proj,up_proj,gate_proj,all}` | `down_proj` | Select edited MLP matrix or matrices. |
| `--max-scale NUMBER` | `10` | Maximum scale after `1 + delta`. |
| `--interactive` | off | Open the neuron-plan editor. |
| `--save-plan PATH` | none | Save the resolved plan. |
| `--save-lora PATH` | none | Export adapter factors for Custom or Identity plans. |

A specification is `L<one-based layer> N<zero-based neuron> <delta>`, for
example `L14 N8949 -1`. A scale of zero removes that projection vector.
`--target all` edits the corresponding neuron in all three MLP projections.

## Analysis and workflows

| Option | Default | Purpose |
|---|---:|---|
| `--evaluation-size N` | `100` | Held-out examples per class. |
| `--seed N` | `0` | Shuffle seed; TOML `split_seed = "none"` preserves file order. |
| `--analysis-batch-size N` | `8` | Prompts per activation-capture batch. |
| `--auto-batch-size` | off | Probe the largest usable analysis batch. |
| `--auto-batch-size-max N` | `64` | Upper bound for the batch-size probe. |
| `--analysis-prompts N` | `0` | Training examples per class; `0` uses all. |
| `--max-sequence-length N` | `512` | Maximum input tokens per prompt. |
| `--top-neurons N` | `10` | Candidate neurons per layer for Identity. |
| `--min-score NUMBER` | `0` | Minimum activation score for selection. |
| `--layers SPEC` | `all` | Layer selection such as `10-20` or `14,15`. |
| `--neuron-delta NUMBER` | `-1` | Identity neuron-plan delta. |
| `--ablation-strength NUMBER` | `0.5` | Refusal-direction ablation strength, from `0` to `1`; `--safety-strength` is an alias. |
| `--evaluate` | off | Generate before/after refusal and harmless held-out evaluations for Refusal Ablation. |
| `--eval-max-new-tokens N` | `64` | Maximum generated tokens per evaluation response. |
| `--eval-batch-size N` | `4` | Prompts per evaluation generation batch. |
| `--study` | off | Search workflow parameters with Optuna. |
| `--study-trials N` | `30` | Search trial count. |
| `--study-startup-trials N` | `10` | Initial random trials. |
| `--study-apply-best` | off | Apply and save the best search result. |
| `--study-capability-weight NUMBER` | `0.5` | Weight for harmless refusal and response-length penalties in Refusal Ablation. |
| `--identity-model-name TEXT` | `the assistant` | Target identity name. |
| `--identity-vendor TEXT` | `an AI lab` | Target vendor or lab. |
| `--identity-owner TEXT` | `an organization` | Target owning organization. |
| `--identity-founder TEXT` | `a research team` | Target founder or creator. |
| `--identity-product-line TEXT` | `an AI product` | Target product line. |
| `--identity-assistant-persona TEXT` | `a helpful assistant` | Target persona description. |

Refusal Ablation (the `safety` compatibility profile) edits MLP `down_proj`
weights with `W' = W - strength * v * (v^T W)`. It does not use `--target` or
`--neuron-delta`. `--evaluate` and `--study` score responses to both held-out
prompt classes. Use this workflow only when you intend to change refusal
behavior.

## Model loading, execution, and output

| Option | Default | Purpose |
|---|---:|---|
| `--dtype {auto,float16,bfloat16,float32}` | `auto` | Model load dtype. |
| `--device-map VALUE` | `auto` | Transformers/Accelerate device map. |
| `--cache-directory PATH`, `--cache-dir PATH` | Hugging Face default | Directory for downloaded model and tokenizer files. |
| `--quantization {none}` | `none` | Full-precision editing only. |
| `--trust-remote-code` | off | Allow model repository Python code to run. |
| `--dry-run` | off | Parse Custom plans or analyze Refusal/Identity without editing. |
| `--yes` | off | Skip the workflow edit confirmation. |
| `--save-directory PATH`, `-o PATH` | none | Save edited Hugging Face weights and manifest. |
| `--generate PROMPT` | none | Generate one response, optionally after loading a manifest. |
| `--max-new-tokens N` | `128` | Maximum tokens for `--generate` or chat. |
| `--chat` | off | Start a terminal chat session. |

Local paths must point to Transformers model folders. Hugging Face IDs are
downloaded when the selected workflow loads the model; inaccessible, invalid,
or unsupported repositories produce a diagnostic with the relevant access or
architecture checks. The interactive UI can move a local model folder to a new
path after explicit confirmation; Hugging Face cache snapshots cannot be moved
this way. Quantized model editing is unsupported.
`--trust-remote-code` executes third-party code. See
[architecture support](architecture_support.md) and
[configuration](config_reference.md) for runtime limits.
