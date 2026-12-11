# Identity workflow

Identity Tweak compares prompts about a supplied target identity with prompts
about the model's current identity. It scores MLP activation differences,
selects neurons, and applies a normal neuron plan. The operation is a prompt-led
weight edit; it does not verify identity facts or guarantee consistent answers.

## Configure a target

Use CLI fields or `[target_identity]` in a TOML file:

```toml
profile = "identity"

[target_identity]
model_name = "Scorpion Assistant"
vendor = "Scorpion Research"
owner = "Assem Sabry"
founder = "Assem Sabry"
product_line = "Scorpion"
assistant_persona = "The Scorpion research assistant"
```

Then run:

```bash
scorpion <model> --config identity.toml --yes --save-directory ./identity-edited
```

The equivalent command-line options are `--identity-model-name`,
`--identity-vendor`, `--identity-owner`, `--identity-founder`,
`--identity-product-line`, and `--identity-assistant-persona`.

## Evaluation and limitations

`--evaluate` reports heuristic scores on held-out identity prompt sets and
harmless capability prompts. Results depend on the base model, system prompt,
chat template, and wording. They do not establish factual accuracy, lasting
identity changes, or general quality. Evaluate independently and preserve the
base model.
