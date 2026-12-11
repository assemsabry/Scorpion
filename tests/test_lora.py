import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from scorpion.lora import plan_to_lora
from scorpion.neurons import NeuronPlan


@pytest.mark.parametrize("target", ["down_proj", "up_proj", "gate_proj", "all"])
def test_lora_factors_reproduce_plan_delta_from_base_weights(runtime, target):
    plan = NeuronPlan.from_text("L1 N0 +1")
    projections = (
        ("up_proj", "gate_proj", "down_proj")
        if target == "all"
        else (target,)
    )
    originals = {
        projection: runtime.projection_weight(1, projection).detach().clone()
        for projection in projections
    }
    runtime.apply_plan(plan, target=target)

    factors = plan_to_lora(runtime, plan, target)
    for projection in projections:
        prefix = runtime.projection_module_name(1, projection)
        a = factors[f"base_model.model.{prefix}.lora_A.weight"]
        b = factors[f"base_model.model.{prefix}.lora_B.weight"]
        delta = b @ a
        expected = torch.zeros_like(originals[projection])
        if projection == "down_proj":
            expected[:, 0] = originals[projection][:, 0]
        else:
            expected[0, :] = originals[projection][0, :]
        torch.testing.assert_close(delta, expected)


def test_lora_factors_combine_multiple_neurons_and_pad_layers(runtime):
    plan = NeuronPlan.from_text("L1 N0 +1; L1 N1 -1; L2 N0 +0.5")
    projections = ("up_proj", "gate_proj", "down_proj")
    originals = {
        (layer, projection): runtime.projection_weight(layer, projection)
        .detach()
        .clone()
        for layer in (1, 2)
        for projection in projections
    }
    runtime.apply_plan(plan, target="all")

    factors = plan_to_lora(runtime, plan, target="all")
    assert len(factors) == len(projections) * 2 * runtime.info.num_layers
    for layer in (1, 2):
        for projection in projections:
            prefix = runtime.projection_module_name(layer, projection)
            a = factors[f"base_model.model.{prefix}.lora_A.weight"]
            b = factors[f"base_model.model.{prefix}.lora_B.weight"]
            assert a.shape[0] == 2
            assert b.shape[1] == 2
            expected = torch.zeros_like(originals[layer, projection])
            edits = {0: 2.0, 1: 0.0} if layer == 1 else {0: 1.5}
            for neuron, scale in edits.items():
                if projection == "down_proj":
                    expected[:, neuron] = (
                        (scale - 1.0) * originals[layer, projection][:, neuron]
                    )
                else:
                    expected[neuron, :] = (
                        (scale - 1.0) * originals[layer, projection][neuron, :]
                    )
            torch.testing.assert_close(b @ a, expected)
