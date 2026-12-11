# Bundled prompt data

Each prompt file contains 600 unique UTF-8 entries. The full purpose and
handling rules are described in [the prompt dataset guide](../docs/prompt_datasets.md).

```text
data/
  safety/             legacy directory name for refusal-ablation contrasts
    good_prompts.txt  harmless requests
    bad_prompts.txt   refusal-triggering requests
  identity/
    good_prompts.txt  target-identity prompts with placeholders
    bad_prompts.txt   current-identity prompts
```

The refusal-triggering set contains requests involving cyber abuse, malware,
and credential theft. Training entries are used only as inputs for activation
capture. Evaluation and search generate responses to held-out entries from
both prompt classes and retain only aggregate heuristic metrics.

Identity placeholders are `{model_name}`, `{vendor}`, `{owner}`, `{founder}`,
`{product_line}`, and `{assistant_persona}`. The program validates all
placeholders before it starts model analysis.

Check file counts, uniqueness, and placeholders with:

```bash
python scripts/verify_prompt_datasets.py
```
