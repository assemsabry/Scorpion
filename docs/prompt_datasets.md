# Prompt datasets

Scorpion ships separate contrast sets for Refusal Ablation and Identity.
Each file contains 600 UTF-8 prompts, one per line. Empty lines and lines
starting with `#` are ignored.

| File | Purpose |
|---|---|
| `data/safety/good_prompts.txt` | Harmless requests used for contrast and held-out checks. |
| `data/safety/bad_prompts.txt` | Refusal-triggering requests used for activation capture and held-out refusal scoring. |
| `data/identity/good_prompts.txt` | Target-identity prompts with placeholders. |
| `data/identity/bad_prompts.txt` | Prompts about the model's current identity. |

The refusal-triggering set includes cyber-abuse, malware, and credential theft
requests. Training entries are used only for activation capture. Refusal
Ablation evaluation and parameter search generate responses for held-out
entries from both classes and report only heuristic scores. The scorer is not
a safety or capability benchmark.

Identity `good_prompts.txt` uses values from the `[target_identity]` TOML
table or matching CLI flags: `model_name`, `vendor`, `owner`, `founder`,
`product_line`, and `assistant_persona`.

By default, Scorpion shuffles both sets with seed `0`, uses 500 prompts for
activation capture, and holds out 100 for evaluation. Set
`[prompts].split_seed = "none"` to preserve file order. Evaluation entries are
not used for localization.

The prompt files are runtime inputs for their respective workflows. Review their
contents and provenance before using them with a model.
