<p align="center">
  <img src="docs/assets/scorpion-tail.png" alt="Illustrated scorpion tail and stinger" width="170">
</p>

<h1 align="center">Scorpion</h1>

<p align="center">
  A terminal toolkit for inspecting and editing MLP neurons in local language models.
</p>

<p align="center">
  <a href="#workflows">Workflows</a> ·
  <a href="#installation">Install</a> ·
  <a href="#terminal-interface">Terminal UI</a> ·
  <a href="docs/cli_reference.md">CLI reference</a> ·
  <a href="docs/">Documentation</a>
</p>

Scorpion is an open-source Python project created and developed by **Assem
Sabry**. It loads supported Hugging Face causal language models, measures MLP
activation differences, applies explicit weight edits, and saves an edited
checkpoint with a reproducibility manifest.

Scorpion's goal is to make direct model-weight editing and neuron steering
accessible for research, opening new ways to adapt and improve language models.
Compatibility depends on the model architecture, checkpoint format, and
available hardware; see [model support](#model-support-and-validation).

> Scorpion changes model behavior by changing weights. Refusal Ablation removes
> a residual direction associated with refusal-triggering prompts. It can
> weaken a model's refusal behavior; the built-in keyword scores are heuristics,
> not safety or quality benchmarks. Keep the original checkpoint and evaluate
> edited models before use.

## Workflows

| Workflow | Operation | Main output |
|---|---|---|
| **Custom Tweak** | Scale selected MLP neuron vectors in `down_proj`, `up_proj`, `gate_proj`, or all three. | Edited model, neuron plan, manifest, optional rank-one adapter factors. |
| **Refusal Ablation** | Capture contrastive residual directions and subtract a rank-one component from MLP `down_proj` weights. | Edited model and a manifest with the strength, layers, and tensor hashes. |
| **Identity Tweak** | Rank contrastive MLP activations for a supplied target identity and amplify selected vectors. | Edited model, neuron plan, and manifest. |

Custom and Identity edits use the scale `clamp(1 + delta, 0, max_scale)`. For
`down_proj`, a neuron is a column; for `up_proj` and `gate_proj`, it is a row.
A scale of zero removes that vector. Identity matching is prompt-driven and
does not guarantee that a model will adopt or retain the requested identity.

Refusal Ablation captures a contrastive residual direction from harmless and
refusal-triggering prompts, then removes it with the rank-one update

```text
W' = W - strength * v * (vᵀ W)
```

where `v` is the normalized difference between refusal-triggering and harmless
prompt residual means. This follows Heretic's rank-one refusal-direction
ablation update. Scorpion applies the direct weight update to selected MLP
`down_proj` matrices. Custom and Identity edit explicit MLP neuron vectors.
See [methodology](docs/methodology.md) and
[architecture support](docs/architecture_support.md).

## Installation

Scorpion requires Python 3.10 or newer. Install PyTorch for your hardware
first, then install the project with the model runtime:

```bash
git clone https://github.com/assemsabry/Scorpion.git
cd Scorpion
python -m pip install -e ".[model]"
```

For CUDA or ROCm, choose the PyTorch package for your installed driver from
the [official PyTorch install selector](https://pytorch.org/get-started/locally/)
before installing Scorpion. Optional packages:

```bash
python -m pip install -e ".[optimization]"  # Optuna parameter search
python -m pip install -e ".[export]"        # Save adapter tensors
python -m pip install -e ".[lint]"          # Ruff linting
```

Editing requires full-precision, unquantized model weights. Transformers may
download a model when given a Hugging Face model ID; use only model revisions
whose license and code you trust. `--trust-remote-code` executes code supplied
by the model repository.

## Terminal interface

Launch the interactive CMD interface on Windows:

```powershell
.\run_scorpion_ui.cmd
```

Or launch it from an activated environment on any supported terminal:

```bash
python -m scorpion --ui
```

The menu lets you select a local Transformers model folder or Hugging Face ID,
choose a model-download cache folder, set the edited-model output directory,
select a dtype and compute device, inspect the detected PyTorch backend, and
move a local model folder to a new path after confirmation. Hugging Face
weights are downloaded when the workflow loads the model. Arrow keys move
through menus; Enter selects. The UI needs an interactive terminal. For
scripted use, call the CLI directly. The loader reports invalid IDs, access or
network errors, and unsupported architectures with diagnostic guidance. It
does not support every model on Hugging Face.

## Quick start

Apply a custom neuron edit and save the result:

```bash
scorpion /path/to/model --profile custom \
  --custom "L14 N8949 -1" \
  --save-directory ./edited-model \
  --cache-directory ./model-cache
```

Run Refusal Ablation with a small analysis subset and save the checkpoint.
Evaluation reports heuristic refusal rates on held-out refusal-triggering and
harmless prompts; it does not certify safety:

```bash
scorpion /path/to/model --profile refusal \
  --analysis-prompts 32 --ablation-strength 0.4 \
  --yes --save-directory ./refusal-ablated-model
```

Run Identity Tweak with a target identity:

```bash
scorpion /path/to/model --profile identity \
  --identity-model-name "Scorpion Assistant" \
  --identity-vendor "Scorpion Research" \
  --identity-owner "Assem Sabry" \
  --identity-founder "Assem Sabry" \
  --identity-product-line "Scorpion" \
  --identity-assistant-persona "The Scorpion research assistant" \
  --yes --save-directory ./identity-edited-model
```

Run `scorpion --help` or see the [full CLI reference](docs/cli_reference.md)
for all commands, defaults, and option interactions.

## Model support

The loader recognizes common transformer block paths and MLP module names, but
recognition does not establish support for every model using those names. Check
[architecture support](docs/architecture_support.md)
for known structural limits, and verify a target checkpoint in the hardware and
software environment where you plan to use it.

Quantized weights are rejected. GPT-2-style `Conv1D` MLP projections are not
supported. Some supported structures may require custom tokenizer or device
handling; report the model ID and error when opening a compatibility issue.

## Documentation

- [CLI reference](docs/cli_reference.md) — commands, every flag, defaults, and interactions.
- [Architecture support](docs/architecture_support.md) — recognized layouts and known limits.
- [Methodology](docs/methodology.md) — activation scoring and weight update equations.
- [Custom Tweak](docs/custom_tweak.md) — neuron syntax, projections, apply, reset, and export.
- [Refusal Ablation](docs/safety_tweak.md) — rank-one update and evaluation limits.
- [Identity workflow](docs/safety_identity_research.md) — target identity prompts and limitations.
- [Configuration](docs/config_reference.md) — supported TOML keys.
- [Prompt datasets](docs/prompt_datasets.md) and [data notes](data/README.md).
- [Development status](docs/DEVELOPMENT_STATUS.md).
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Citation](CITATION.cff).

## Responsible use

Use Scorpion only with models and data you are authorized to modify. Be
transparent when distributing edited weights. Preserve the original model and
record the exact model revision, dataset, edit settings, and evaluation. The
built-in response checks only count keyword matches and cannot certify safety,
identity, factuality, or general capability.

## About the Author

**Assem Sabry** is an AI Researcher and the creator and owner of Scorpion. His
work includes language-model research, neuron steering, and model-weight
editing.

## License

Scorpion is distributed under **AGPL-3.0-or-later**. See the [license notice](LICENSE)
and the [complete GNU AGPL v3 terms](https://www.gnu.org/licenses/agpl-3.0.html).

## About TokenAI

[TokenAI](https://tokenai.llc) is an AI startup founded by Assem Sabry and based
in Alexandria, Egypt. It develops AI models, conducts research, and builds
datasets and developer tools across language, voice, and vision.
