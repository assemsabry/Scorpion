# Local validation

Run this record from the repository root. It describes checks completed on
2026-12-11 for the Scorpion 0.1.0 workspace on Windows with Python 3.12.

## Checks completed

| Check | Result |
|---|---|
| `python -m pytest -q -p no:cacheprovider --basetemp "$env:TEMP\scorpion-pytest-heretic"` | 134 passed |
| `python -m compileall -q src` | Passed |
| `python scripts/verify_prompt_datasets.py` | Passed; four files, 600 unique prompts each |
| PowerShell: set `$env:PYTHONPATH = 'src'`, then run `python -m scorpion --help` | Passed; CLI options rendered |
| PowerShell: set `$env:PYTHONPATH = 'src'`, then run `python -m scorpion --version` | Passed; `scorpion 0.1.0` |

The automated workflow tests create a tiny Llama-compatible fixture. They cover
plan parsing, the three workflow paths, tensor edits, activation and residual
capture, saved-weight checks, manifests, and LoRA factor files. These results
do not establish behavior on arbitrary Hugging Face checkpoints or the quality
of an edit on a production model. Two regression checks verify the Heretic
rank-one subtraction and confirm that strength `1.0` removes the selected
weight projection.

## Checks still required

- Run all three workflows against downloaded Hugging Face model weights on the
  designated AWS GPU host and preserve the exact model revision, command lines,
  logs, and artifacts.
- Record GPU and multi-GPU behavior, model save/reload behavior, and response
  quality on an independent harmless evaluation set.
- Load exported LoRA adapters with PEFT in a separate process.
- Run Ruff linting; Ruff is not installed in the current environment.
- Complete a security scan with a successful discovery manifest.

The AWS host timed out on SSH port 22 during the 2026-12-11 preflight; no
project files were uploaded and no model was downloaded or tested there. The
automated security Deep Scan also stopped before producing a discovery
manifest because its Windows execution worker could not create a sandboxed
session. Neither result is a clean scan or a model compatibility result.
The scan failure response did not return a scan ID, so its saved findings and
pending candidate inventory could not be retrieved; their counts are unknown.
