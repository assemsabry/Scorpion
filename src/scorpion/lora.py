"""LoRA adapter export for neuron edits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .neurons import NeuronPlan

if TYPE_CHECKING:
    from .model import ModelRuntime

LORA_FILE_NAME = "adapter_model.safetensors"


def plan_to_lora(
    runtime: ModelRuntime, plan: NeuronPlan, target: str = "down_proj"
) -> dict[str, Any]:
    """Convert a neuron plan into exact PEFT-style LoRA adapter tensors.

    Each plan entry scales one neuron column (or row) of a projection. A rank-1
    LoRA adapter with adapter ``B @ A`` reproduces that scaling exactly: the
    delta is the column or row that changes by ``scale - 1``.
    """
    try:
        import torch
    except ModuleNotFoundError as error:  # pragma: no cover - runtime guard
        raise RuntimeError("PyTorch is required to export an adapter") from error

    from .model import PROJECTIONS

    runtime.validate_plan(plan, target)
    grouped: dict[str, tuple[list[Any], list[Any]]] = {}
    projections = PROJECTIONS if target == "all" else (target,)
    for edit in plan:
        for projection in projections:
            weight = runtime.projection_weight(edit.layer, projection)
            delta = edit.scale - 1.0
            original = runtime.original_projection_vector(
                edit.layer, projection, edit.neuron
            )
            if projection == "down_proj":
                adapter_b = (delta * original).reshape(-1, 1)
                adapter_a = torch.zeros(
                    (1, int(weight.shape[1])), dtype=weight.dtype, device=weight.device
                )
                adapter_a[0, edit.neuron] = 1.0
            else:
                adapter_a = original.reshape(1, -1)
                adapter_b = torch.zeros(
                    (int(weight.shape[0]), 1), dtype=weight.dtype, device=weight.device
                )
                adapter_b[edit.neuron, 0] = delta

            prefix = runtime.projection_module_name(edit.layer, projection)
            a_factors, b_factors = grouped.setdefault(prefix, ([], []))
            a_factors.append(adapter_a)
            b_factors.append(adapter_b)

    if not grouped:
        raise ValueError("Cannot export an empty neuron plan")

    # PEFT uses one rank for every target module. Pad modules that have fewer
    # edited neurons with zero factors, while preserving exact W' - W deltas.
    rank = max(len(a_factors) for a_factors, _ in grouped.values())
    params: dict[str, Any] = {}
    for prefix, (a_factors, b_factors) in grouped.items():
        adapter_a = torch.cat(a_factors, dim=0)
        adapter_b = torch.cat(b_factors, dim=1)
        if len(a_factors) < rank:
            missing = rank - len(a_factors)
            adapter_a = torch.cat(
                [adapter_a, adapter_a.new_zeros((missing, adapter_a.shape[1]))], dim=0
            )
            adapter_b = torch.cat(
                [adapter_b, adapter_b.new_zeros((adapter_b.shape[0], missing))], dim=1
            )
        params[f"base_model.model.{prefix}.lora_A.weight"] = (
            adapter_a.detach().to(device="cpu").contiguous()
        )
        params[f"base_model.model.{prefix}.lora_B.weight"] = (
            adapter_b.detach().to(device="cpu").contiguous()
        )
    return params


def save_lora(
    runtime: ModelRuntime,
    plan: NeuronPlan,
    target: str,
    directory: str | Path,
) -> Path:
    """Write the LoRA adapter files into a directory."""
    try:
        from safetensors.torch import save_file
    except ModuleNotFoundError as error:  # pragma: no cover - runtime guard
        raise RuntimeError(
            "safetensors is required to export an adapter; install scorpion[export]"
        ) from error

    from .model import PROJECTIONS

    adapter_params = plan_to_lora(runtime, plan, target)
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_path = out_dir / LORA_FILE_NAME
    save_file(adapter_params, str(lora_path))
    rank = next(
        value.shape[0]
        for key, value in adapter_params.items()
        if key.endswith("lora_A.weight")
    )
    config = {
        "base_model_name_or_path": runtime.info.model_id,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": rank,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": sorted({
            runtime.projection_module_name(edit.layer, projection)
            for edit in plan
            for projection in (
                PROJECTIONS if target == "all" else (target,)
            )
        }),
    }
    (out_dir / "adapter_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    return lora_path
