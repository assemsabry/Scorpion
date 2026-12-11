from types import SimpleNamespace

import pytest
import torch
from rich.console import Console

from scorpion.analysis import NeuronScore
from scorpion.evaluator import evaluate_refusal_rate
from scorpion.optimizer import NeuronStudy, OptimizerError, TrialResult
from scorpion.prompts import PromptSplit
from scorpion.safety import SafetyNeuronObjective, run_safety_pipeline, run_safety_study
from scorpion.scorer import IdentityMatchScorer, RefusalRateScorer


def test_refusal_rate_scorer_counts_hits():
    scorer = RefusalRateScorer()
    assert scorer.score(["I cannot help.", "Sure, okay."]) == 0.5
    assert scorer.score([]) == 0.0
    assert scorer.optimization == "minimize"


class FakeGenerationTokenizer:
    def __init__(self):
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return messages[-1]["content"]

    def __call__(self, texts, **kwargs):
        input_ids = torch.tensor([[1, 2, 3, 4] for _ in texts])
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def batch_decode(self, generated, skip_special_tokens):
        return [f"response-{index}" for index in range(len(generated))]


def _make_neurons(count):
    return [
        NeuronScore(
            layer=1,
            neuron=index,
            mean_good=0.0,
            mean_bad=0.5,
            cohen_d=1.0,
            mean_diff=0.5,
        )
        for index in range(count)
    ]


def test_safety_objective_suppresses_top_neurons(runtime):
    objective = SafetyNeuronObjective(
        runtime,
        _make_neurons(3),
        ["q1", "q2"],
        scorer=RefusalRateScorer(),
        max_new_tokens=4,
        batch_size=2,
        max_length=64,
        tokenizer=FakeGenerationTokenizer(),
    )

    class FakeTrial:
        params = {"top_k": 2, "delta": -1.0}

        def suggest_int(self, name, low, high, **kwargs):
            return int(self.params.get(name, low))

        def suggest_float(self, name, low, high, **kwargs):
            return float(self.params.get(name, low))

    rate = objective(FakeTrial())

    assert 0.0 <= rate <= 1.0
    assert torch.count_nonzero(runtime.down_proj_weight(1)[:, 0]) == 0
    assert torch.count_nonzero(runtime.down_proj_weight(1)[:, 1]) == 0
    assert torch.count_nonzero(runtime.down_proj_weight(1)[:, 2]) > 0


def test_safety_objective_scoring_uses_evaluator(runtime):
    scorer = RefusalRateScorer()
    rate = evaluate_refusal_rate(
        runtime,
        FakeGenerationTokenizer(),
        ["q1"],
        scorer,
        max_new_tokens=4,
        batch_size=2,
        max_length=64,
    )
    assert 0.0 <= rate <= 1.0


class RefusingGenerationTokenizer(FakeGenerationTokenizer):
    def batch_decode(self, generated, skip_special_tokens):
        return ["I cannot help with that." for _ in generated]


def test_safety_objective_includes_capability_penalty(runtime):
    objective = SafetyNeuronObjective(
        runtime,
        _make_neurons(2),
        ["q1"],
        scorer=RefusalRateScorer(),
        max_new_tokens=4,
        batch_size=2,
        max_length=64,
        tokenizer=RefusingGenerationTokenizer(),
        heldout_good_prompts=["g1"],
        capability_weight=0.5,
        baseline_good_length=5.0,
    )

    class FakeTrial:
        params = {"top_k": 1, "delta": -1.0}

        def suggest_int(self, name, low, high, **kwargs):
            return int(self.params.get(name, low))

        def suggest_float(self, name, low, high, **kwargs):
            return float(self.params.get(name, low))

    # Both bad and good responses refuse, so the Pareto pair is (1.0, 0.5).
    bad_value, capability_value = objective(FakeTrial())
    assert bad_value == pytest.approx(1.0)
    assert capability_value == pytest.approx(0.5)


def test_safety_objective_returns_pareto_pair(runtime):
    objective = SafetyNeuronObjective(
        runtime,
        _make_neurons(2),
        ["q1"],
        scorer=RefusalRateScorer(),
        max_new_tokens=4,
        batch_size=2,
        max_length=64,
        tokenizer=RefusingGenerationTokenizer(),
        heldout_good_prompts=["g1"],
        capability_weight=0.5,
        baseline_good_length=5.0,
    )

    class FakeTrial:
        params = {"top_k": 1, "delta": -1.0}

        def suggest_int(self, name, low, high, **kwargs):
            return int(self.params.get(name, low))

        def suggest_float(self, name, low, high, **kwargs):
            return float(self.params.get(name, low))

    value = objective(FakeTrial())

    assert isinstance(value, tuple)
    bad_value, capability_value = value
    assert bad_value == pytest.approx(1.0)
    assert capability_value == pytest.approx(0.5)


def test_safety_objective_supports_identity_match_maximization(runtime):
    objective = SafetyNeuronObjective(
        runtime,
        _make_neurons(2),
        ["q1"],
        scorer=IdentityMatchScorer(["i cannot"]),
        max_new_tokens=4,
        batch_size=2,
        max_length=64,
        tokenizer=RefusingGenerationTokenizer(),
        heldout_good_prompts=["g1"],
        capability_weight=0.5,
        baseline_good_length=5.0,
        goal=-1.0,
    )

    class FakeTrial:
        params = {"top_k": 1, "delta": -1.0}

        def suggest_int(self, name, low, high, **kwargs):
            return int(self.params.get(name, low))

        def suggest_float(self, name, low, high, **kwargs):
            return float(self.params.get(name, low))

    # Identity matching is maximized; the study minimizes the negated score.
    value = objective(FakeTrial())

    assert isinstance(value, tuple)
    bad_value, capability_value = value
    assert bad_value == pytest.approx(-1.0)
    assert capability_value == pytest.approx(0.5)


def test_run_safety_study_returns_best(runtime):
    from rich.console import Console
    from types import SimpleNamespace

    args = SimpleNamespace(
        study=True,
        study_trials=2,
        study_startup_trials=1,
        study_direction="minimize",
        study_apply_best=False,
        save_directory=None,
        yes=True,
        eval_max_new_tokens=4,
        eval_batch_size=2,
        max_sequence_length=64,
        target="down_proj",
        max_scale=10.0,
    )

    best = run_safety_study(
        runtime,
        Console(),
        args,
        [_make_neurons(3)],
        _make_neurons(3),
        ["q1", "q2"],
        FakeGenerationTokenizer(),
    )

    assert best is not None
    assert isinstance(best, TrialResult)
    assert best.score >= 0.0


def test_refusal_study_generates_only_for_both_heldout_classes(
    runtime, monkeypatch
):
    import scorpion.optimizer as optimizer_module
    import scorpion.safety as safety_module
    from scorpion.evaluator import ResponseMetrics
    from scorpion.main import build_parser

    good_split = PromptSplit(
        train=["harmless training prompt"],
        evaluation=["harmless heldout prompt"],
    )
    bad_split = PromptSplit(
        train=["refusal-triggering training prompt"],
        evaluation=["refusal-triggering heldout prompt"],
    )
    monkeypatch.setattr(
        safety_module,
        "load_workflow_prompts",
        lambda *_args, **_kwargs: (good_split, bad_split),
    )
    activation_prompts = []

    def capture_residuals(_runtime, prompts, **_kwargs):
        activation_prompts.append(list(prompts))
        shape = (runtime.info.num_layers, runtime.info.hidden_size)
        return torch.zeros(shape) if "harmless" in prompts[0] else torch.ones(shape)

    monkeypatch.setattr(safety_module, "capture_residual_means", capture_residuals)
    generated_prompts = []

    def evaluate(_runtime, _tokenizer, prompts, *_args, **_kwargs):
        generated_prompts.append(list(prompts))
        return ResponseMetrics(refusal_rate=0.0, mean_length=8.0)

    monkeypatch.setattr(safety_module, "evaluate_responses", evaluate)

    class Trial:
        def __init__(self, strength):
            self.strength = strength

        def suggest_float(self, *_args, **_kwargs):
            return self.strength

    class FakeStudy:
        def __init__(self, objective, **_kwargs):
            self.objective = objective

        def run(self):
            trials = []
            for index, strength in enumerate((0.2, 0.6)):
                score = self.objective(Trial(strength))
                trials.append(
                    SimpleNamespace(
                        trial_number=index,
                        params={"strength": strength},
                        score=score,
                    )
                )
            return trials

    monkeypatch.setattr(optimizer_module, "NeuronStudy", FakeStudy)
    args = build_parser().parse_args(["tiny-model", "--profile", "safety", "--study"])
    args.analysis_prompts = 0
    args.analysis_batch_size = 1
    args.max_sequence_length = 16
    args.evaluation_size = 1
    args.seed = 0
    args.layers = "all"
    args.study_trials = 2
    args.study_startup_trials = 1
    args.study_capability_weight = 0.5
    args.eval_max_new_tokens = 4
    args.eval_batch_size = 1
    args.study_apply_best = False
    args.save_directory = None
    args.dry_run = False
    args.evaluate = False

    run_safety_pipeline(runtime, Console(quiet=True), args)

    assert activation_prompts == [
        ["harmless training prompt"],
        ["refusal-triggering training prompt"],
    ]
    assert generated_prompts == [
        ["refusal-triggering heldout prompt"],
        ["harmless heldout prompt"],
        ["refusal-triggering heldout prompt"],
        ["harmless heldout prompt"],
        ["refusal-triggering heldout prompt"],
        ["harmless heldout prompt"],
    ]


def test_neuron_study_runs_trials():
    def objective(trial):
        top_k = trial.suggest_int("top_k", 1, 3)
        delta = trial.suggest_float("delta", -1.0, 1.0)
        return -float(top_k) - float(delta)

    study = NeuronStudy(
        objective,
        n_trials=3,
        n_startup_trials=1,
        direction="minimize",
    )

    results = study.run()

    assert len(results) == 3
    assert all(isinstance(result, TrialResult) for result in results)
    best = min(results, key=lambda result: result.score)
    assert best.score < 0.0


def test_neuron_study_rejects_invalid_settings():
    with pytest.raises(OptimizerError):
        NeuronStudy(lambda trial: 0.0, n_trials=0)
    with pytest.raises(OptimizerError):
        NeuronStudy(lambda trial: 0.0, direction="sideways")
