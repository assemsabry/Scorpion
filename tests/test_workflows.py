import json
from types import SimpleNamespace

import pytest
from rich.console import Console

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from scorpion.custom import run_custom_pipeline
from scorpion.main import build_parser
from scorpion.neurons import NeuronPlan
from scorpion.safety import run_safety_pipeline


class TinyTokenizer:
    pad_token = "<pad>"
    pad_token_id = 0
    eos_token_id = 2
    chat_template = None

    def __call__(self, texts, **kwargs):
        encoded = []
        for text in texts:
            values = list(text.encode("utf-8"))[:5]
            tokens = [3 + value % 60 for value in values] or [3]
            encoded.append((tokens + [4, 5])[:8])
        width = max(map(len, encoded))
        ids = torch.zeros((len(encoded), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for index, row in enumerate(encoded):
            ids[index, : len(row)] = torch.tensor(row)
            mask[index, : len(row)] = 1
        return {"input_ids": ids, "attention_mask": mask}

    def save_pretrained(self, directory):
        return (str(directory),)


def _pipeline_args(save_directory, **overrides):
    args = build_parser().parse_args(["tiny-model"])
    args.analysis_prompts = 2
    args.analysis_batch_size = 2
    args.max_sequence_length = 12
    args.evaluation_size = 2
    args.seed = 11
    args.layers = "all"
    args.top_neurons = 1
    args.min_score = -1_000_000.0
    args.neuron_delta = -1.0
    args.ablation_strength = 0.5
    args.dry_run = False
    args.evaluate = False
    args.study = False
    args.yes = True
    args.save_directory = str(save_directory)
    args.target = "down_proj"
    args.max_scale = 10.0
    args.save_plan = None
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_custom_workflow_edits_and_saves_tiny_model(runtime, tmp_path):
    runtime.tokenizer = TinyTokenizer()
    before = runtime.down_proj_weight(1).detach().clone()
    plan = NeuronPlan.from_text("L1 N0 -1")

    run_custom_pipeline(
        runtime,
        plan,
        Console(quiet=True),
        save_directory=str(tmp_path / "custom"),
        interactive=False,
    )

    assert torch.count_nonzero(runtime.down_proj_weight(1)[:, 0]) == 0
    assert not torch.equal(runtime.down_proj_weight(1), before)
    output = tmp_path / "custom"
    assert (output / "config.json").is_file()
    assert not (output / "scorpion_lora.safetensors").exists()
    manifest = json.loads((output / "scorpion_manifest.json").read_text())
    entry = manifest["edits"][0]
    assert len(entry["edited_sha256"]) == 64
    applied = [
        SimpleNamespace(
            edit=SimpleNamespace(layer=entry["layer"], neuron=entry["neuron"]),
            projection=entry["projection"],
            new_norm=entry["new_norm"],
            edited_sha256=entry["edited_sha256"],
        )
    ]
    assert runtime.verify_saved(output, applied)


def test_refusal_ablation_workflow_edits_and_saves_tiny_model(runtime, tmp_path):
    runtime.tokenizer = TinyTokenizer()
    before = runtime.down_proj_weight(1).detach().clone()

    run_safety_pipeline(
        runtime,
        Console(quiet=True),
        _pipeline_args(tmp_path / "safety"),
    )

    assert not torch.equal(runtime.down_proj_weight(1), before)
    output = tmp_path / "safety"
    assert (output / "scorpion_manifest.json").is_file()
    manifest = json.loads((output / "scorpion_manifest.json").read_text())
    layers = manifest["layers"]
    assert layers
    assert all(len(layer["edited_sha256"]) == 64 for layer in layers)
    assert runtime.verify_directional_saved(
        output,
        [
            SimpleNamespace(
                layer=entry["layer"],
                edited_sha256=entry["edited_sha256"],
            )
            for entry in layers
        ],
    )


def test_identity_workflow_boosts_and_saves_tiny_model(runtime, tmp_path):
    runtime.tokenizer = TinyTokenizer()
    before = runtime.down_proj_weight(1).detach().clone()
    identity = {
        "model_name": "Scorpion Test Model",
        "vendor": "Test Lab",
        "owner": "Test Organization",
        "founder": "Test Creator",
        "product_line": "Test Assistant",
        "assistant_persona": "The test lab assistant",
    }

    run_safety_pipeline(
        runtime,
        Console(quiet=True),
        _pipeline_args(tmp_path / "identity"),
        profile="identity",
        identity_values=identity,
    )

    assert not torch.equal(runtime.down_proj_weight(1), before)
    output = tmp_path / "identity"
    assert (output / "scorpion_manifest.json").is_file()
    manifest = json.loads((output / "scorpion_manifest.json").read_text())
    entry = manifest["edits"][0]
    assert len(entry["edited_sha256"]) == 64
    applied = [
        SimpleNamespace(
            edit=SimpleNamespace(layer=entry["layer"], neuron=entry["neuron"]),
            projection=entry["projection"],
            new_norm=entry["new_norm"],
            edited_sha256=entry["edited_sha256"],
        )
    ]
    assert runtime.verify_saved(output, applied)
