import pytest

torch = pytest.importorskip("torch")

from scorpion.residual_edit import (
    ResidualDirectionError,
    apply_residual_ablation,
    capture_residual_means,
    residual_directions,
)


def test_residual_directions_are_normalized_and_orthogonal():
    good = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    bad = torch.tensor([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0]])

    directions = residual_directions(good, bad, orthogonalize=True)

    torch.testing.assert_close(directions.norm(dim=1), torch.ones(2))
    torch.testing.assert_close((directions * good).sum(dim=1), torch.zeros(2))


def test_residual_directions_default_to_normalized_bad_minus_good():
    good = torch.tensor([[1.0, 0.0, 0.0]])
    bad = torch.tensor([[1.0, 2.0, 2.0]])

    directions = residual_directions(good, bad)

    torch.testing.assert_close(directions, torch.tensor([[0.0, 2**-0.5, 2**-0.5]]))


def test_residual_directions_reject_degenerate_contrasts():
    values = torch.tensor([[1.0, 2.0]])
    with pytest.raises(ResidualDirectionError, match="degenerate"):
        residual_directions(values, values)


def test_directional_edit_matches_heretic_rank_one_ablation_and_resets(runtime):
    weight = runtime.down_proj_weight(1)
    original = weight.detach().clone()
    untouched = runtime.down_proj_weight(2).detach().clone()
    directions = torch.zeros((runtime.info.num_layers, runtime.info.hidden_size))
    directions[:, 0] = 1.0

    results = apply_residual_ablation(
        runtime,
        directions,
        strength=0.75,
        layers=[1],
    )

    vector = directions[0]
    expected = original - 0.75 * vector[:, None] @ (vector @ original)[None, :]
    torch.testing.assert_close(weight, expected)
    assert len(results) == 1
    assert results[0].layer == 1
    assert len(results[0].edited_sha256) == 64
    torch.testing.assert_close(runtime.down_proj_weight(2), untouched)
    assert runtime.reset_directional_edits() == 1
    torch.testing.assert_close(weight, original)


def test_directional_edit_reduces_selected_direction_by_strength(runtime):
    weight = runtime.down_proj_weight(1)
    original = weight.detach().float().clone()
    directions = torch.zeros((runtime.info.num_layers, runtime.info.hidden_size))
    directions[:, 0] = 1.0

    apply_residual_ablation(runtime, directions, strength=0.5, layers=[1])

    direction = directions[0]
    before = direction @ original
    after = direction @ weight.float()
    torch.testing.assert_close(after, before * 0.5)


def test_directional_edit_fully_removes_selected_direction_at_strength_one(runtime):
    weight = runtime.down_proj_weight(1)
    directions = torch.zeros((runtime.info.num_layers, runtime.info.hidden_size))
    directions[:, 0] = 1.0

    apply_residual_ablation(runtime, directions, strength=1.0, layers=[1])

    torch.testing.assert_close(directions[0] @ weight.float(), torch.zeros_like(weight[0]))


def test_directional_edit_rejects_zero_selected_direction(runtime):
    directions = torch.zeros((runtime.info.num_layers, runtime.info.hidden_size))
    directions[1, 0] = 1.0

    with pytest.raises(ResidualDirectionError, match="direction is zero"):
        apply_residual_ablation(runtime, directions, strength=0.5, layers=[1])


def test_directional_edit_verifies_saved_tensor_hash(runtime, tmp_path):
    directions = torch.zeros((runtime.info.num_layers, runtime.info.hidden_size))
    directions[:, 0] = 1.0
    results = apply_residual_ablation(runtime, directions, strength=0.5)
    saved = runtime.save(tmp_path / "ablated")

    assert runtime.verify_directional_saved(saved, results)
    assert not runtime.verify_directional_saved(saved, [])

    runtime.reset_directional_edits()
    runtime.save(saved)
    assert not runtime.verify_directional_saved(saved, results)


def test_capture_residual_means_on_tiny_model(runtime):
    class TinyTokenizer:
        pad_token = "<pad>"
        pad_token_id = 0
        eos_token_id = 2
        chat_template = None

        def __call__(self, texts, **kwargs):
            ids = [3 + sum(text.encode("utf-8")) % 60 for text in texts]
            input_ids = torch.tensor([[token, 4, 5] for token in ids])
            return {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
            }

    runtime.tokenizer = TinyTokenizer()
    means = capture_residual_means(
        runtime,
        ["harmless prompt", "another prompt", "harmful prompt"],
        batch_size=2,
        max_length=8,
    )

    assert tuple(means.shape) == (runtime.info.num_layers, runtime.info.hidden_size)
    assert torch.isfinite(means).all()
