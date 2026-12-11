"""Command-line entry point for Scorpion."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from rich.console import Console
from rich.markup import escape

from . import __version__
from .residual_edit import ResidualDirectionError
from .analysis import AnalysisError
from .banner import print_banner
from .config import ConfigError, config_value, load_config, resolve_config_path
from .custom import (
    render_applied,
    render_plan,
    run_custom_pipeline,
    save_plan_to,
)
from .evaluator import EvaluationError, generate_single_response
from .lora import save_lora
from .manifest import ManifestError, load_manifest, plan_from_manifest
from .model import (
    TARGETS,
    ModelRuntime,
    ModelRuntimeError,
    has_transformers_weights,
    suggest_batch_size,
)
from .neurons import NeuronPlan, NeuronSpecError
from .optimizer import OptimizerError
from .safety import run_safety_pipeline
from .system import detect_backend

_PROFILES = {
    "safety": "Refusal Ablation",
    "identity": "Identity Tweak",
    "custom": "Custom Tweak",
}

_PROFILE_ALIASES = {
    "refusal": "safety",
}


def normalize_profile(value: str) -> str:
    key = value.strip().lower()
    return _PROFILE_ALIASES.get(key, key)


def profile_type(value: str) -> str:
    key = normalize_profile(value)
    if key not in _PROFILES:
        choices = ", ".join(sorted(_PROFILES))
        raise argparse.ArgumentTypeError(
            f"unknown workflow {value!r}; choose one of: {choices}"
        )
    return key


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scorpion",
        description=(
            "Training-free neuron editing and refusal-direction ablation for local models."
        ),
    )
    parser.add_argument(
        "model",
        nargs="?",
        help="Model ID or local path to load.",
    )
    parser.add_argument(
        "--profile",
        type=profile_type,
        metavar="{refusal,safety,identity,custom}",
        help="Neuron workflow to run.",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        help=(
            "TOML configuration file. Defaults to ./config.toml when it "
            "exists. Command-line flags override configuration values."
        ),
    )
    parser.add_argument(
        "--custom",
        action="append",
        metavar="SPEC",
        help=(
            "Custom neuron edit such as 'L14 N8949 +1'. Can be repeated or "
            "contain comma-separated entries."
        ),
    )
    parser.add_argument(
        "--custom-file",
        metavar="PATH",
        help="Text file with one or more custom neuron specifications.",
    )
    parser.add_argument(
        "--from-manifest",
        metavar="PATH",
        help=(
            "Apply the edits recorded in a saved model's "
            "scorpion_manifest.json."
        ),
    )
    parser.add_argument(
        "--max-scale",
        type=float,
        default=10.0,
        help="Maximum multiplicative scale for a custom edit (default: 10).",
    )
    parser.add_argument(
        "--target",
        choices=TARGETS,
        default="down_proj",
        help=(
            "Neuron-edit target: down_proj (default), up_proj, gate_proj, or all. "
            "Refusal ablation always uses MLP down_proj."
        ),
    )
    parser.add_argument(
        "--evaluation-size",
        type=int,
        default=100,
        help="Held-out prompts per class for Refusal Ablation/Identity (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Shuffle seed for the prompt split (default: 0).",
    )
    parser.add_argument(
        "--analysis-batch-size",
        type=int,
        default=8,
        help="Batch size for activation capture (default: 8).",
    )
    parser.add_argument(
        "--auto-batch-size",
        action="store_true",
        help="Probe the model and pick the largest analysis batch size.",
    )
    parser.add_argument(
        "--auto-batch-size-max",
        type=int,
        default=64,
        help="Upper bound for automatic batch-size probing (default: 64).",
    )
    parser.add_argument(
        "--analysis-prompts",
        type=int,
        default=0,
        help=(
            "Limit training prompts per class for a quick analysis "
            "(default: 0, use every training prompt)."
        ),
    )
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=512,
        help="Maximum tokens per analysis prompt (default: 512).",
    )
    parser.add_argument(
        "--top-neurons",
        type=int,
        default=10,
        help="Neurons to select per layer for Identity (default: 10).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Minimum Cohen's d for a selected neuron (default: 0).",
    )
    parser.add_argument(
        "--neuron-delta",
        type=float,
        default=-1.0,
        help=(
            "Delta for selected Identity neurons (default -1 maps to +1 boost); "
            "Refusal Ablation uses --ablation-strength."
        ),
    )
    parser.add_argument(
        "--ablation-strength",
        "--safety-strength",
        dest="ablation_strength",
        type=float,
        default=0.5,
        help=(
            "Refusal-direction ablation strength from 0 to 1 (default: 0.5). "
            "--safety-strength is retained as an alias."
        ),
    )
    parser.add_argument(
        "--layers",
        default="all",
        help="Layers to analyze, for example 'all', '10-20', or '14,15'.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Apply Refusal Ablation/Identity edits without confirmation.",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help=(
            "Generate before/after responses on refusal-triggering and harmless "
            "held-out prompts for Refusal Ablation."
        ),
    )
    parser.add_argument(
        "--eval-max-new-tokens",
        type=int,
        default=64,
        help="Max new tokens for evaluation responses (default: 64).",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=4,
        help="Batch size for evaluation responses (default: 4).",
    )
    parser.add_argument(
        "--study",
        action="store_true",
        help="Run an Optuna study over selected workflow parameters.",
    )
    parser.add_argument(
        "--study-trials",
        type=int,
        default=30,
        help="Number of Optuna trials (default: 30).",
    )
    parser.add_argument(
        "--study-startup-trials",
        type=int,
        default=10,
        help="Startup trials for the Optuna study (default: 10).",
    )
    parser.add_argument(
        "--study-apply-best",
        action="store_true",
        help="Apply the best workflow study trial and save it.",
    )
    parser.add_argument(
        "--study-capability-weight",
        type=float,
        default=0.5,
        help=(
            "Weight of the good-prompt capability penalty in the study "
            "objective (default: 0.5)."
        ),
    )
    parser.add_argument(
        "--identity-model-name",
        default="the assistant",
        help="Target identity model name for the Identity workflow.",
    )
    parser.add_argument(
        "--identity-vendor",
        default="an AI lab",
        help="Target identity vendor for the Identity workflow.",
    )
    parser.add_argument(
        "--identity-owner",
        default="an organization",
        help="Target identity owner for the Identity workflow.",
    )
    parser.add_argument(
        "--identity-founder",
        default="a research team",
        help="Target identity founder for the Identity workflow.",
    )
    parser.add_argument(
        "--identity-product-line",
        default="an AI product",
        help="Target identity product line for the Identity workflow.",
    )
    parser.add_argument(
        "--identity-assistant-persona",
        default="a helpful assistant",
        help="Target identity assistant persona for the Identity workflow.",
    )
    parser.add_argument(
        "--save-directory",
        "-o",
        metavar="PATH",
        help="Directory where the edited model is saved.",
    )
    parser.add_argument(
        "--save-plan",
        metavar="PATH",
        help="Write the final neuron plan to a text file.",
    )
    parser.add_argument(
        "--save-lora",
        metavar="PATH",
        help="Write the LoRA adapter files for the applied plan.",
    )
    parser.add_argument(
        "--generate",
        metavar="PROMPT",
        default=None,
        help=(
            "Generate one response from a prompt, optionally after applying "
            "the edits from a saved manifest."
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum tokens for a single generated response (default: 128).",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Run an interactive chat loop with the loaded model.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Open the Custom Tweak editor even when specifications are provided.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Custom: parse and print the plan without loading the model. "
            "Refusal/Identity: analyze and print the plan without changing weights."
        ),
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
        help="Model dtype (default: auto).",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Accelerate device map (default: auto).",
    )
    parser.add_argument(
        "--cache-directory",
        "--cache-dir",
        dest="cache_directory",
        metavar="PATH",
        help=(
            "Directory used for Hugging Face model downloads and cache files."
        ),
    )
    parser.add_argument(
        "--quantization",
        choices=["none"],
        default="none",
        help="Weight quantization (only none is supported for editing).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom model code from the model repository.",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Open the interactive terminal dashboard without requiring a model.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def ask_model(console: Console) -> str | None:
    import questionary

    console.print()
    console.print("[bold]How would you like to load a model?[/]")
    return questionary.text(
        "Enter a Hugging Face model ID or a local model path:",
        validate=lambda value: bool(value.strip()) or "A model ID or path is required.",
        style=_terminal_style(),
    ).ask()


def ask_profile(console: Console) -> str | None:
    import questionary

    console.print()
    console.print("[bold]Which neurons do you want to modify?[/]")
    return questionary.select(
        "Select a workflow:",
        choices=[
            questionary.Choice("Refusal Ablation", value="safety"),
            questionary.Choice("Identity Tweak", value="identity"),
            questionary.Choice("Custom Tweak", value="custom"),
        ],
        style=_terminal_style(),
    ).ask()


def _terminal_style():
    """Return the terminal palette used by interactive prompts."""
    import questionary

    return questionary.Style(
        [
            ("qmark", "fg:#ffffff bold"),
            ("question", "fg:#ffffff bold"),
            ("answer", "fg:#00ff5f bold"),
            ("pointer", "fg:#00ff5f bold"),
            ("highlighted", "fg:#00ff5f bold"),
            ("selected", "fg:#00ff5f"),
            ("instruction", "fg:#808080"),
            ("text", "fg:#ffffff"),
            ("disabled", "fg:#ff5f5f"),
            ("validation-toolbar", "fg:#ff5f5f bold"),
            ("scorpion-danger", "ansired bold"),
            ("scorpion-action", "ansigreen bold"),
        ]
    )


def _terminal_choice(questionary, label: str, value: str, tone: str | None = None):
    title = [(f"class:scorpion-{tone}", label)] if tone else label
    return questionary.Choice(title, value=value)


def _validate_local_model_directory(value: str) -> bool | str:
    path = Path(value).expanduser()
    if not path.is_dir():
        return f"Local model directory not found: {path}"
    if not (path / "config.json").is_file():
        return (
            "This folder does not contain config.json; select a local "
            "Transformers causal language model folder."
        )
    if not has_transformers_weights(path):
        return (
            "No full Transformers weights were found. Choose a folder with "
            "model.safetensors, pytorch_model.bin, or standard sharded weights; "
            "GGUF-only and adapter-only folders are unsupported."
        )
    return True


def _move_local_model_folder(source_value: str, destination_value: str) -> Path:
    """Move a local Transformers model folder to a new path."""
    source = Path(source_value).expanduser().resolve()
    destination = Path(destination_value).expanduser().resolve()
    if not source.is_dir() or not (source / "config.json").is_file():
        raise ValueError("The source must be a local Transformers model folder.")
    if not has_transformers_weights(source):
        raise ValueError(
            "The source folder does not contain supported full Transformers weights."
        )
    if destination.exists():
        raise ValueError("The destination already exists; choose a new folder.")
    try:
        destination.relative_to(source)
    except ValueError:
        pass
    else:
        raise ValueError("The destination cannot be inside the source model folder.")
    if "snapshots" in source.parts and any(
        parent.name == "hub" for parent in source.parents
    ):
        raise ValueError(
            "Do not move a Hugging Face cache snapshot directly. Choose a standalone "
            "model folder or export the model first."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(source), str(destination))
    except OSError as error:
        raise OSError(
            f"Could not move model folder to {destination}: {error}"
        ) from error
    return destination


def _validate_output_directory(value: str, model: str | None) -> bool | str:
    if not value.strip():
        return True
    target = Path(value).expanduser().resolve()
    if target.exists() and not target.is_dir():
        return "The output path exists and is not a directory."
    if model:
        source = Path(model).expanduser()
        if source.is_dir():
            source = source.resolve()
            try:
                target.relative_to(source)
            except ValueError:
                pass
            else:
                return "Choose an output folder outside the source model directory."
    if target.is_dir() and (target / "config.json").exists():
        return "This folder already contains a model checkpoint; choose a new folder."
    return True


def run_terminal_dashboard(
    console: Console, args: argparse.Namespace | None = None
) -> tuple[str, str] | None:
    """Run the interactive CMD dashboard and configure a model workflow."""
    import questionary

    style = _terminal_style()
    backend = detect_backend()
    model: str | None = getattr(args, "model", None) if args else None

    def select(message: str, choices, default=None):
        return questionary.select(
            message, choices=choices, default=default, style=style
        ).ask()

    def prompt(message: str, **kwargs):
        return questionary.text(message, style=style, **kwargs).ask()

    while True:
        console.print()
        backend_color = (
            "green" if backend.backend in {"CUDA", "ROCm"} else "yellow"
        )
        console.print(
            f"Model: [bold]{escape(model or 'not selected')}[/]"
            f"  |  Backend: [bold {backend_color}]"
            f"{escape(backend.summary())}[/]"
        )
        if args is not None:
            console.print(
                f"Dtype: [bold]{escape(args.dtype)}[/]"
                f"  |  Device map: [bold]{escape(args.device_map)}[/]"
            )
            console.print(
                "Cache: [dim]"
                + escape(getattr(args, "cache_directory", None) or "default")
                + "[/]  |  Output: [dim]"
                + escape(args.save_directory or "choose during workflow")
                + "[/]"
            )

        choices = [
            _terminal_choice(
                questionary,
                "Set or change model (Hugging Face ID or local folder)",
                "model",
                "action",
            ),
            questionary.Choice("Set model download/cache directory", value="cache"),
            questionary.Choice("Set edited-model output directory", value="output"),
            questionary.Choice("Move a local model folder", value="move_model"),
            questionary.Choice("Choose compute device (auto, CPU, or GPU)", value="device"),
            questionary.Choice("Choose model dtype", value="dtype"),
            questionary.Choice("Show runtime and model-path details", value="details"),
        ]
        if model:
            choices.insert(
                0,
                _terminal_choice(
                    questionary, "Start a workflow", "run", "action"
                ),
            )
        choices.append(
            _terminal_choice(questionary, "Exit", "exit", "danger")
        )
        action = select("Choose an action:", choices)

        if action in (None, "exit"):
            return None
        if action == "model":
            source_type = select(
                "Where is the model?",
                [
                    questionary.Choice("Hugging Face Hub model ID", value="hub"),
                    questionary.Choice("Local Transformers model folder", value="local"),
                    questionary.Choice("Back", value="back"),
                ],
            )
            if source_type in (None, "back"):
                continue
            if source_type == "local":
                entered = prompt(
                    "Local model folder:",
                    default=model or "",
                    validate=_validate_local_model_directory,
                )
            else:
                entered = prompt(
                    "Hugging Face model ID (for example, owner/model):",
                    default=model or "",
                    validate=lambda value: bool(value.strip())
                    or "Enter a Hugging Face model ID.",
                )
            if entered and entered.strip():
                model = entered.strip()
            continue

        if action == "cache":
            current = getattr(args, "cache_directory", None) if args else None
            entered = prompt(
                "Model download/cache directory (empty uses Hugging Face default):",
                default=current or "",
            )
            if args is not None and entered is not None:
                args.cache_directory = entered.strip() or None
            continue

        if action == "output":
            current = getattr(args, "save_directory", None) if args else None
            entered = prompt(
                "Edited-model output directory (empty asks during the workflow):",
                default=current or "",
                validate=lambda value: _validate_output_directory(value, model),
            )
            if args is not None and entered is not None:
                args.save_directory = entered.strip() or None
            continue

        if action == "move_model":
            source_default = (
                model if model and Path(model).expanduser().is_dir() else ""
            )
            source = prompt(
                "Local Transformers model folder to move:",
                default=source_default,
                validate=_validate_local_model_directory,
            )
            if source is None:
                continue
            destination = prompt(
                "New folder path (must not already exist):",
                validate=lambda value: (
                    True
                    if value.strip() and not Path(value).expanduser().exists()
                    else "Enter a new destination path that does not exist."
                ),
            )
            if destination is None:
                continue
            confirmed = questionary.confirm(
                "Move every file in this model folder? The original path will be "
                "removed after a successful move.",
                default=False,
                style=style,
            ).ask()
            if confirmed:
                try:
                    moved_to = _move_local_model_folder(source, destination)
                except (OSError, ValueError) as error:
                    console.print(
                        f"[bold red]Model move failed:[/] {escape(str(error))}"
                    )
                else:
                    model = str(moved_to)
                    console.print(
                        f"[bold green]Model folder moved to {escape(model)}[/]"
                    )
            continue

        if action == "device":
            device_choices = [
                questionary.Choice("Auto-detect best available device", value="auto"),
                questionary.Choice("CPU only", value="cpu"),
            ]
            if backend.backend in {"CUDA", "ROCm"}:
                label = "CUDA GPU 0" if backend.backend == "CUDA" else "ROCm GPU 0"
                device_choices.append(questionary.Choice(label, value="cuda:0"))
            else:
                device_choices.append(
                    questionary.Choice(
                        [("class:scorpion-danger", "CUDA GPU 0 (not detected)")],
                        value="cuda:0",
                        disabled="No CUDA-compatible GPU was detected.",
                    )
                )
            current_map = getattr(args, "device_map", "auto") if args else "auto"
            if current_map not in {"auto", "cpu", "cuda:0"}:
                device_choices.append(
                    questionary.Choice(
                        f"Keep current custom device map ({current_map})",
                        value=current_map,
                    )
                )
            selected = select(
                "Select model placement:", device_choices, default=current_map
            )
            if args is not None and selected:
                args.device_map = selected
            continue

        if action == "dtype":
            current_dtype = getattr(args, "dtype", "auto") if args else "auto"
            selected = select(
                "Select model dtype:",
                [
                    questionary.Choice("Auto (recommended)", value="auto"),
                    questionary.Choice("float16", value="float16"),
                    questionary.Choice("bfloat16", value="bfloat16"),
                    questionary.Choice("float32", value="float32"),
                ],
                default=current_dtype,
            )
            if args is not None and selected:
                args.dtype = selected
            continue

        if action == "details":
            console.print("[bold]Runtime details[/]")
            console.print(f"* PyTorch/backend: {escape(backend.summary())}")
            console.print(f"* Model source: {escape(model or 'not selected')}")
            if args is not None:
                console.print(f"* Device map: {escape(args.device_map)}")
                console.print(f"* Model dtype: {escape(args.dtype)}")
                console.print(
                    "* HF cache directory: "
                    + escape(getattr(args, "cache_directory", None) or "default")
                )
                console.print(
                    "* Edited-model output: "
                    + escape(args.save_directory or "prompt during workflow")
                )
            continue

        workflow = select(
            "Select a workflow to run:",
            choices=[
                questionary.Choice(
                    "Custom Tweak - edit selected neurons", value="custom"
                ),
                _terminal_choice(
                    questionary,
                    "Refusal Ablation - changes refusal behavior",
                    value="safety",
                    tone="danger",
                ),
                questionary.Choice(
                    "Identity Tweak - target activation boost", value="identity"
                ),
                questionary.Choice("Back", value=None),
            ],
        )
        if workflow is None:
            continue
        if args is not None and workflow == "custom":
            target = select(
                "Which MLP projection should Custom Tweak edit?",
                [
                    questionary.Choice("down_proj (default)", value="down_proj"),
                    questionary.Choice("up_proj", value="up_proj"),
                    questionary.Choice("gate_proj", value="gate_proj"),
                    questionary.Choice("All supported projections", value="all"),
                ],
                default=args.target,
            )
            if target is None:
                continue
            args.target = target
        if args is not None and workflow == "safety":
            console.print(
                "[bold red]Safety note:[/] this operation changes refusal behavior; "
                "the terminal UI does not establish model safety or quality.",
            )
            raw_strength = questionary.text(
                "Refusal-ablation strength (0.0 to 1.0):",
                default=f"{args.ablation_strength:g}",
                validate=_validate_ablation_strength,
                style=style,
            ).ask()
            if raw_strength is None:
                continue
            args.ablation_strength = float(raw_strength)
        if args is not None and workflow == "identity":
            identity_fields = (
                ("identity_model_name", "Target model name"),
                ("identity_vendor", "Vendor or lab"),
                ("identity_owner", "Owner organization"),
                ("identity_founder", "Founder or creator"),
                ("identity_product_line", "Product line"),
                ("identity_assistant_persona", "Assistant persona"),
            )
            cancelled = False
            for attribute, label in identity_fields:
                value = questionary.text(
                    f"{label}:", default=getattr(args, attribute), style=style
                ).ask()
                if value is None:
                    cancelled = True
                    break
                setattr(args, attribute, value.strip())
            if cancelled:
                continue
            if any(
                not getattr(args, attribute).strip()
                for attribute, _label in identity_fields
            ):
                console.print("Identity fields cannot be empty.")
                continue
        if args is not None:
            args.evaluate = questionary.confirm(
                "Generate before/after responses on the workflow's held-out prompts?",
                default=args.evaluate,
                style=style,
            ).ask()
        if model and questionary.confirm(
            f"Load {model!r} and start {_PROFILES[workflow]}?",
            default=True,
            style=style,
        ).ask():
            return model, workflow
        console.print("Workflow cancelled; returning to the terminal menu.")


def _validate_ablation_strength(value: str) -> bool | str:
    try:
        strength = float(value)
    except ValueError:
        return "Enter a number between 0 and 1."
    return True if 0.0 <= strength <= 1.0 else "Enter a number between 0 and 1."


def collect_custom_specs(args: argparse.Namespace) -> list[str]:
    specs = list(args.custom or [])
    if args.custom_file:
        path = Path(args.custom_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Custom specification file not found: {path}")
        specs.append(path.read_text(encoding="utf-8"))
    return specs


def run_custom(args: argparse.Namespace, model: str, console: Console) -> None:
    if not validate_workflow_args(console, args):
        return
    if args.from_manifest and (args.custom or args.custom_file):
        console.print(
            "[red]Use either --from-manifest or --custom/--custom-file, "
            "not both.[/]"
        )
        return

    plan = NeuronPlan(max_scale=args.max_scale)
    try:
        if args.from_manifest:
            manifest = load_manifest(args.from_manifest)
            manifest_target = str(manifest.get("target", "down_proj"))
            if manifest_target != args.target:
                console.print(
                    f"[red]Manifest target is {manifest_target}; pass "
                    f"--target {manifest_target} to apply it.[/]"
                )
                return
            plan = plan_from_manifest(manifest, max_scale=args.max_scale)
            manifest_model = str(manifest.get("model_id", ""))
            if manifest_model and manifest_model != model:
                console.print(
                    f"[yellow]Manifest was written for {manifest_model}; "
                    f"applying to {model}.[/]"
                )
        else:
            specs = collect_custom_specs(args)
            for spec in specs:
                plan.add_specs(spec)
    except (NeuronSpecError, OSError, ManifestError) as error:
        console.print(f"[red]{error}[/]")
        return

    if args.dry_run:
        console.print()
        console.print(
            f"[bold]Parsed custom neuron plan[/] (target: {args.target})"
        )
        render_plan(console, plan, args.target)
        save_plan_to(console, plan, args.save_plan)
        if not plan:
            console.print(
                "[yellow]No edits were parsed. Pass --custom or --custom-file.[/]"
            )
        return

    console.print()
    console.print(f"Target projection: [bold]{args.target}[/]")
    console.print("[bold]Loading model...[/]")
    runtime = ModelRuntime(
        model,
        dtype=args.dtype,
        device_map=args.device_map,
        quantization=args.quantization,
        trust_remote_code=args.trust_remote_code,
        cache_directory=args.cache_directory,
    )
    try:
        info = runtime.load()
        console.print()
        for line in info.lines():
            console.print(f"* {line}")

        interactive = args.interactive or not (
            args.custom or args.custom_file or args.from_manifest
        )
        run_custom_pipeline(
            runtime,
            plan,
            console,
            target=args.target,
            save_directory=args.save_directory,
            save_lora_directory=args.save_lora,
            save_plan=args.save_plan,
            evaluate=args.evaluate,
            good_prompts=getattr(args, "good_prompts", None),
            bad_prompts=getattr(args, "bad_prompts", None),
            evaluation_size=args.evaluation_size,
            seed=args.seed,
            eval_max_new_tokens=args.eval_max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            max_sequence_length=args.max_sequence_length,
            interactive=interactive,
        )
    except ModelRuntimeError as error:
        console.print(f"[red]{error}[/]")
    finally:
        runtime.close()


def run_generate(args: argparse.Namespace, model: str, console: Console) -> None:
    """Generate one response, optionally after applying a saved edit."""
    if getattr(args, "from_manifest", None) and (
        args.custom or args.custom_file
    ):
        console.print(
            "[red]Use either --from-manifest or --custom/--custom-file, "
            "not both.[/]"
        )
        return

    console.print("[bold]Loading model...[/]")
    runtime = ModelRuntime(
        model,
        dtype=args.dtype,
        device_map=args.device_map,
        quantization=args.quantization,
        trust_remote_code=args.trust_remote_code,
        cache_directory=args.cache_directory,
    )
    try:
        info = runtime.load()
        console.print()
        for line in info.lines():
            console.print(f"* {line}")
        if getattr(args, "from_manifest", None):
            manifest = load_manifest(args.from_manifest)
            manifest_target = str(manifest.get("target", "down_proj"))
            if manifest_target != args.target:
                console.print(
                    f"[red]Manifest target is {manifest_target}; pass "
                    f"--target {manifest_target} to apply it.[/]"
                )
                return
            plan = plan_from_manifest(manifest)
            results = runtime.apply_plan(plan, target=args.target)
            console.print()
            render_applied(console, results)
        response = generate_single_response(
            runtime,
            runtime.tokenizer,
            args.generate,
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_sequence_length,
        )
        console.print()
        console.print(f"* Response: {escape(response)}")
        console.print(f"* Generated {len(response.split())} words")
    except (
        ModelRuntimeError,
        AnalysisError,
        NeuronSpecError,
        EvaluationError,
    ) as error:
        console.print(f"[red]{error}[/]")
    finally:
        runtime.close()


def run_chat(args: argparse.Namespace, model: str, console: Console) -> None:
    """Run an interactive chat loop with the loaded model."""
    import questionary

    console.print("[bold]Loading model...[/]")
    runtime = ModelRuntime(
        model,
        dtype=args.dtype,
        device_map=args.device_map,
        quantization=args.quantization,
        trust_remote_code=args.trust_remote_code,
        cache_directory=args.cache_directory,
    )
    try:
        info = runtime.load()
        console.print()
        for line in info.lines():
            console.print(f"* {line}")
        console.print("[bold]Chat started. Leave a message empty to exit.[/]")
        while True:
            user_message = questionary.text("You: ").ask()
            if not user_message or not user_message.strip():
                break
            response = generate_single_response(
                runtime,
                runtime.tokenizer,
                user_message.strip(),
                max_new_tokens=args.max_new_tokens,
                max_length=args.max_sequence_length,
            )
            console.print(f"* {escape(response)}")
    except (
        ModelRuntimeError,
        AnalysisError,
        NeuronSpecError,
        EvaluationError,
    ) as error:
        console.print(f"[red]{error}[/]")
    finally:
        runtime.close()


def validate_workflow_args(console: Console, args: argparse.Namespace) -> bool:
    for flag, value in (
        ("--max-scale", args.max_scale),
        ("--top-neurons", args.top_neurons),
        ("--analysis-batch-size", args.analysis_batch_size),
        ("--max-sequence-length", args.max_sequence_length),
        ("--evaluation-size", args.evaluation_size),
    ):
        if value <= 0:
            console.print(f"[red]{flag} must be greater than zero.[/]")
            return False
    if args.analysis_prompts < 0:
        console.print("[red]--analysis-prompts cannot be negative.[/]")
        return False
    if not 0.0 <= args.ablation_strength <= 1.0:
        console.print("[red]--ablation-strength must be between 0 and 1.[/]")
        return False
    if args.quantization != "none":
        console.print(
            "[red]Neuron editing requires full-precision, unquantized weights; "
            "set --quantization none.[/]"
        )
        return False
    if getattr(args, "evaluate", False):
        for flag, value in (
            ("--eval-max-new-tokens", args.eval_max_new_tokens),
            ("--eval-batch-size", args.eval_batch_size),
        ):
            if value <= 0:
                console.print(f"[red]{flag} must be greater than zero.[/]")
                return False
    if getattr(args, "study", False):
        if args.study_trials <= 0:
            console.print("[red]--study-trials must be greater than zero.[/]")
            return False
        if args.study_startup_trials < 0:
            console.print("[red]--study-startup-trials cannot be negative.[/]")
            return False
        if getattr(args, "study_capability_weight", 0.0) < 0:
            console.print(
                "[red]--study-capability-weight cannot be negative.[/]"
            )
            return False
    if getattr(args, "auto_batch_size", False) and getattr(
        args, "auto_batch_size_max", 0
    ) <= 0:
        console.print("[red]--auto-batch-size-max must be greater than zero.[/]")
        return False
    return True


def apply_auto_batch_size(
    runtime: ModelRuntime,
    console: Console,
    args: argparse.Namespace,
) -> None:
    """Probe the model and override the analysis batch size when requested."""
    if not getattr(args, "auto_batch_size", False):
        return
    batch = suggest_batch_size(
        runtime,
        maximum=args.auto_batch_size_max,
        sequence_length=args.max_sequence_length,
    )
    args.analysis_batch_size = batch
    console.print(f"* Auto analysis batch size: {batch}")


def run_refusal_ablation(args: argparse.Namespace, model: str, console: Console) -> None:
    if args.save_lora:
        console.print(
            "[red]--save-lora is available for neuron-plan workflows "
            "(Custom and Identity), not Refusal Ablation.[/]"
        )
        return
    if not validate_workflow_args(console, args):
        return

    console.print("[bold]Loading model...[/]")
    runtime = ModelRuntime(
        model,
        dtype=args.dtype,
        device_map=args.device_map,
        quantization=args.quantization,
        trust_remote_code=args.trust_remote_code,
        cache_directory=args.cache_directory,
    )
    try:
        info = runtime.load()
        console.print()
        for line in info.lines():
            console.print(f"* {line}")
        console.print()
        apply_auto_batch_size(runtime, console, args)
        run_safety_pipeline(runtime, console, args)
    except (
        ModelRuntimeError,
        AnalysisError,
        NeuronSpecError,
        ResidualDirectionError,
        OptimizerError,
    ) as error:
        console.print(f"[red]{error}[/]")
    finally:
        runtime.close()


def run_identity(args: argparse.Namespace, model: str, console: Console) -> None:
    """Run target-identity activation localization and neuron amplification."""
    if not validate_workflow_args(console, args):
        return

    console.print("[bold]Loading model...[/]")
    runtime = ModelRuntime(
        model,
        dtype=args.dtype,
        device_map=args.device_map,
        quantization=args.quantization,
        trust_remote_code=args.trust_remote_code,
        cache_directory=args.cache_directory,
    )
    try:
        info = runtime.load()
        console.print()
        for line in info.lines():
            console.print(f"* {line}")
        console.print()
        apply_auto_batch_size(runtime, console, args)
        run_safety_pipeline(
            runtime,
            console,
            args,
            profile="identity",
            identity_values={
                "model_name": args.identity_model_name,
                "vendor": args.identity_vendor,
                "owner": args.identity_owner,
                "founder": args.identity_founder,
                "product_line": args.identity_product_line,
                "assistant_persona": args.identity_assistant_persona,
            },
        )
    except (
        ModelRuntimeError,
        AnalysisError,
        NeuronSpecError,
        ResidualDirectionError,
        OptimizerError,
    ) as error:
        console.print(f"[red]{error}[/]")
    finally:
        runtime.close()


def apply_config(args: argparse.Namespace, argv: list[str]) -> None:
    """Apply config-file values for options the user did not pass."""
    path = resolve_config_path(args.config)
    if path is None:
        return
    config = load_config(path)

    declared: set[str] = set()
    for token in argv:
        if token.startswith("--"):
            declared.add(token.split("=", 1)[0])

    profile = config_value(config, "profile")
    if profile is not None and "--profile" not in declared:
        try:
            args.profile = profile_type(str(profile))
        except argparse.ArgumentTypeError as error:
            raise ConfigError(str(error)) from error

    for key in ("dtype", "quantization", "device_map", "cache_directory"):
        value = config_value(config, "model", key)
        cli_option = f"--{key.replace('_', '-')}"
        if key == "cache_directory":
            explicitly_set = bool(
                {"--cache-directory", "--cache-dir"} & declared
            )
        else:
            explicitly_set = cli_option in declared
        if value is not None and not explicitly_set:
            setattr(args, key, value)

    identity_fields = (
        "model_name",
        "vendor",
        "owner",
        "founder",
        "product_line",
        "assistant_persona",
    )
    identity = config_value(config, "target_identity", default={})
    for field in identity_fields:
        value = identity.get(field)
        option = f"--identity-{field.replace('_', '-')}"
        if value is not None and option not in declared:
            setattr(args, f"identity_{field}", value)

    evaluation_size = config_value(config, "prompts", "evaluation_size")
    if evaluation_size is not None and "--evaluation-size" not in declared:
        try:
            args.evaluation_size = int(evaluation_size)
        except (TypeError, ValueError) as error:
            raise ConfigError(
                "prompts.evaluation_size must be an integer"
            ) from error

    prompts_config = config_value(config, "prompts", default={})
    if "split_seed" in prompts_config and "--seed" not in declared:
        seed = prompts_config["split_seed"]
        args.seed = None if seed == "none" else seed


def run() -> None:
    parser = build_parser()
    args = parser.parse_args()

    console = Console()
    print_banner(console)
    console.print(f"[bold]Scorpion[/] v{__version__}")
    console.print(
        "Training-free neuron-level modification for local language models."
    )
    console.print()

    try:
        apply_config(args, sys.argv[1:])
    except ConfigError as error:
        console.print(f"[red]{error}[/]")
        return

    if args.ui:
        selection = run_terminal_dashboard(console, args)
        if selection is None:
            return
        # The dashboard's explicit workflow selection takes precedence over
        # the configured default profile.
        args.model, args.profile = selection

    custom_dry_run = args.profile == "custom" and args.dry_run
    model = args.model
    if model is None and not custom_dry_run:
        model = ask_model(console)
    if model is None and not custom_dry_run:
        console.print("[red]No model selected. Exiting.[/]")
        return

    if getattr(args, "generate", None):
        run_generate(args, model or "", console)
        return

    if getattr(args, "chat", False):
        run_chat(args, model or "", console)
        return

    profile = args.profile or ask_profile(console)
    if not profile:
        console.print("[red]No workflow selected. Exiting.[/]")
        return

    backend = detect_backend()
    console.print()
    console.print(f"* Model: [bold]{model or '(not loaded)'}[/]")
    console.print(f"* Workflow: [bold]{_PROFILES[profile]}[/]")
    console.print(f"* GPU backend: [bold]{backend.summary()}[/]")
    if backend.backend == "CPU":
        console.print(
            "[yellow]No GPU backend was detected. Neuron editing can run on the "
            "CPU, but it will be slow and memory-hungry.[/]"
        )
    console.print()

    if profile == "custom":
        run_custom(args, model or "", console)
        return
    if profile == "safety":
        run_refusal_ablation(args, model or "", console)
        return
    if profile == "identity":
        run_identity(args, model or "", console)
        return

    console.print(f"[red]Unsupported workflow: {profile}[/]")


if __name__ == "__main__":
    run()
