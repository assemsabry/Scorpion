# Configuration reference

Scorpion loads `./config.toml` when it exists, or the file passed to
`--config PATH`. Explicit command-line flags override configuration values.

## Supported keys

```toml
profile = "custom" # custom, refusal, or identity; safety is a legacy alias

[model]
dtype = "auto"       # auto, float16, bfloat16, or float32
quantization = "none" # full-precision editing only
device_map = "auto"
cache_directory = "./model-cache" # optional Hugging Face download/cache folder

[prompts]
evaluation_size = 100
split_seed = 0 # use "none" to keep prompt file order

[target_identity]
model_name = "Scorpion Assistant"
vendor = "Scorpion Research"
owner = "Assem Sabry"
founder = "Assem Sabry"
product_line = "Scorpion"
assistant_persona = "The Scorpion research assistant"
```

`profile = "refusal"` selects refusal-direction ablation; `profile = "safety"`
is accepted as a compatibility alias. `[model]` controls the Transformers dtype,
quantization setting, device map, and optional Hugging Face cache folder.
`[prompts]` sets the held-out count and shuffle seed. `[target_identity]`
supplies defaults for Identity Tweak; the matching CLI options take precedence.

The editing runtime currently requires unquantized weights, so use
`quantization = "none"`. Unknown keys and unsupported values are rejected
before model loading. See [CLI reference](cli_reference.md) for the complete
command-line interface.
