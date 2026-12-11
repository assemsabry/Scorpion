# Model architecture support

Scorpion edits dense two-dimensional MLP weight matrices in Hugging Face
causal language models. The loader recognizes several common transformer
container paths, but a recognized path is not proof that a model is supported.

## Recognized structure

| Component | Recognized names |
|---|---|
| Transformer blocks | `model.layers`, `transformer.h`, `model.decoder.layers`, `gpt_neox.layers`, `transformer.blocks` |
| MLP module | `mlp`, `feed_forward`, `ffn` |
| Down projection | `down_proj`, `dense_4h_to_h` |
| Up projection | `up_proj` |
| Gate projection | `gate_proj` |

The runtime validates matrix dimensions, target neuron indices, layer ranges,
and saved edit hashes. It rejects quantized weights and GPT-2-style `Conv1D`
MLP projections. Custom and Identity can select the available projections;
Refusal Ablation uses only the MLP `down_proj` matrices.

## Verified coverage

The automated suite uses a tiny locally constructed Llama-style model to test
editing, analysis, saving, reloading, and manifest verification. No broader
architecture claim is made from this fixture. Real-model coverage should be
recorded in [validation records](validation/), including the exact model ID and
revision, Transformers and PyTorch versions, device, workflow, output hash,
and save verification result.

## Runtime requirements

- Python 3.10 or newer.
- PyTorch and Transformers installed with a build matching the selected CPU or
  GPU environment.
- Full-precision model weights for edits. `--dtype float16` and
  `--dtype bfloat16` are supported when the model and hardware support them.
- A usable tokenizer and chat template for generation/evaluation. Activation
  analysis can use a tokenizer with padding or EOS support.
- Enough host or GPU memory to load the model and save a complete checkpoint.

`--trust-remote-code` executes code distributed by a model repository. Use it
only when the repository and revision are trusted.
