"""Refusal-direction ablation for dense transformer projection weights.

The implementation follows Heretic's rank-one ablation update:
``W' = W - strength * v * (v.T @ W)``. Scorpion applies the update directly
to selected MLP down-projections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence
import hashlib

from .analysis import _format_prompt

if TYPE_CHECKING:
    from .model import ModelRuntime


class ResidualDirectionError(RuntimeError):
    """Raised when a residual-direction edit cannot be applied."""


@dataclass(frozen=True)
class DirectionEditResult:
    layer: int
    strength: float
    direction_norm: float
    original_norm: float
    edited_norm: float
    edited_sha256: str | None = None


def _tensor_sha256(tensor: Any) -> str:
    """Hash the exact stored tensor bytes on CPU."""
    import torch

    raw = tensor.detach().to(device="cpu").contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


def residual_directions(
    good_means: Any,
    bad_means: Any,
    *,
    orthogonalize: bool = False,
    eps: float = 1e-8,
) -> Any:
    """Return normalized bad-minus-good directions, one row per layer."""
    import torch
    import torch.nn.functional as F

    if good_means.shape != bad_means.shape or good_means.ndim != 2:
        raise ResidualDirectionError(
            "Good and bad residual means must be equal-shaped layer matrices"
        )
    good = good_means.float()
    direction = bad_means.float() - good
    if orthogonalize:
        good_unit = F.normalize(good, p=2, dim=1, eps=eps)
        direction = direction - (direction * good_unit).sum(dim=1, keepdim=True) * good_unit
    norms = torch.linalg.vector_norm(direction, dim=1, keepdim=True)
    if torch.any(norms <= eps):
        invalid = torch.nonzero(norms.squeeze(1) <= eps).flatten().tolist()
        raise ResidualDirectionError(
            "Residual direction is degenerate for layer(s): "
            + ", ".join(str(index + 1) for index in invalid)
        )
    return direction / norms


def capture_residual_means(
    runtime: "ModelRuntime",
    prompts: Sequence[str],
    *,
    batch_size: int = 4,
    max_length: int = 512,
) -> Any:
    """Capture each transformer block's first non-padding residual vector."""
    if not runtime.is_loaded or runtime.tokenizer is None:
        raise ResidualDirectionError("A loaded model and tokenizer are required")
    if not prompts:
        raise ResidualDirectionError("At least one prompt is required")
    if batch_size <= 0 or max_length <= 0:
        raise ResidualDirectionError("batch_size and max_length must be positive")

    import torch

    tokenizer = runtime.tokenizer
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ResidualDirectionError("Tokenizer must define a pad or EOS token")
        tokenizer.pad_token = tokenizer.eos_token

    device = runtime.info.device
    layers = runtime.transformer_layers
    sums: list[Any] = [torch.zeros(runtime.info.hidden_size) for _ in layers]
    counts = [0 for _ in layers]
    masks: list[Any | None] = [None]
    handles = []

    for layer_index, layer in enumerate(layers):
        def hook(_module: Any, _inputs: tuple[Any, ...], output: Any, index: int = layer_index) -> None:
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(hidden) or hidden.ndim != 3:
                raise ResidualDirectionError(
                    f"Transformer block {index + 1} returned no [batch, seq, hidden] states"
                )
            mask = masks[0]
            if mask is None or mask.ndim != 2 or tuple(mask.shape) != tuple(hidden.shape[:2]):
                raise ResidualDirectionError("Token mask does not match block output")
            mask = mask.to(device=hidden.device, dtype=torch.bool)
            valid = mask.any(dim=1)
            first_positions = mask.to(torch.int64).argmax(dim=1)
            batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
            selected = hidden[batch_indices[valid], first_positions[valid], :]
            if selected.numel():
                sums[index].add_(selected.detach().float().sum(dim=0).cpu())
                counts[index] += int(selected.shape[0])

        handles.append(layer.register_forward_hook(hook))

    try:
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                texts = [_format_prompt(tokenizer, prompt) for prompt in batch]
                encoded = tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                masks[0] = encoded["attention_mask"]
                encoded = {
                    key: value.to(device) if hasattr(value, "to") else value
                    for key, value in encoded.items()
                }
                try:
                    runtime.model(**encoded, use_cache=False)
                except TypeError:
                    runtime.model(**encoded)
    finally:
        for handle in handles:
            handle.remove()

    missing = [str(index + 1) for index, count in enumerate(counts) if count == 0]
    if missing:
        raise ResidualDirectionError("No residuals captured for layer(s): " + ", ".join(missing))
    return torch.stack([total / count for total, count in zip(sums, counts)])


def apply_residual_ablation(
    runtime: "ModelRuntime",
    directions: Any,
    *,
    strength: float,
    layers: Sequence[int] | None = None,
) -> list[DirectionEditResult]:
    """Ablate a contrastive direction in selected MLP down-projections."""
    import torch

    if not runtime.is_loaded:
        raise ResidualDirectionError("Model is not loaded")
    if not 0.0 <= strength <= 1.0:
        raise ResidualDirectionError("Ablation strength must be between 0 and 1")
    if directions.ndim != 2 or directions.shape[0] != runtime.info.num_layers:
        raise ResidualDirectionError("One residual direction is required for each layer")
    selected_layers = (
        list(range(1, runtime.info.num_layers + 1))
        if layers is None
        else sorted(set(int(layer) for layer in layers))
    )
    invalid = [layer for layer in selected_layers if layer < 1 or layer > runtime.info.num_layers]
    if invalid:
        raise ResidualDirectionError(
            "Layer selection outside valid range: " + ", ".join(map(str, invalid))
        )
    if not selected_layers:
        raise ResidualDirectionError("Select at least one layer to edit")
    if not torch.isfinite(directions).all():
        raise ResidualDirectionError("Residual directions contain non-finite values")
    selected_directions = directions[
        torch.tensor(selected_layers, dtype=torch.long, device=directions.device) - 1
    ]
    direction_norms = torch.linalg.vector_norm(selected_directions.float(), dim=1)
    if torch.any(direction_norms <= 1e-8):
        invalid_layers = [
            layer
            for layer, norm in zip(selected_layers, direction_norms.tolist())
            if norm <= 1e-8
        ]
        raise ResidualDirectionError(
            "Residual direction is zero for layer(s): "
            + ", ".join(map(str, invalid_layers))
        )
    runtime.reset_directional_edits()
    results: list[DirectionEditResult] = []
    try:
        for layer_index, direction in enumerate(directions, start=1):
            if layer_index not in selected_layers:
                continue
            weight = runtime.projection_weight(layer_index, "down_proj")
            if weight.shape[0] != direction.numel():
                raise ResidualDirectionError(
                    f"Layer {layer_index} residual size {direction.numel()} does not "
                    f"match down_proj output size {weight.shape[0]}"
                )
            original = weight.detach().float().clone()
            unit = torch.nn.functional.normalize(
                direction.to(device=weight.device, dtype=torch.float32), dim=0
            )
            low_rank_delta = (-float(strength) * unit[:, None]) @ (
                unit @ original
            )[None, :]
            edited = original + low_rank_delta
            runtime._directional_originals[layer_index] = original.to(dtype=weight.dtype)
            with torch.no_grad():
                weight.copy_(edited.to(dtype=weight.dtype))
            results.append(
                DirectionEditResult(
                    layer=layer_index,
                    strength=float(strength),
                    direction_norm=float(unit.norm().item()),
                    original_norm=float(original.norm().item()),
                    edited_norm=float(edited.norm().item()),
                    edited_sha256=_tensor_sha256(weight),
                )
            )
    except Exception:
        runtime.reset_directional_edits()
        raise
    return results
