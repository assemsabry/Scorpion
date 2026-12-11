import pytest

from scorpion.optimizer import NeuronStudy, OptimizerError, TrialResult, pareto_front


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


def test_neuron_study_supports_multi_objective():
    def objective(trial):
        top_k = trial.suggest_int("top_k", 1, 2)
        return (float(top_k), float(top_k) * 2.0)

    study = NeuronStudy(
        objective,
        n_trials=2,
        n_startup_trials=1,
        direction=("minimize", "minimize"),
    )

    results = study.run()

    assert len(results) == 2
    for result in results:
        assert isinstance(result.score, float)
        assert result.capability is not None
        assert result.capability >= result.score


def test_pareto_front_returns_non_dominated_trials():
    results = [
        TrialResult(trial_number=0, params={}, score=0.2, capability=0.9),
        TrialResult(trial_number=1, params={}, score=0.3, capability=0.2),
        TrialResult(trial_number=2, params={}, score=0.3, capability=0.3),
    ]

    front = pareto_front(results)

    assert [result.trial_number for result in front] == [0, 1]


def test_neuron_study_rejects_invalid_settings():
    with pytest.raises(OptimizerError):
        NeuronStudy(lambda trial: 0.0, n_trials=0)
    with pytest.raises(OptimizerError):
        NeuronStudy(lambda trial: 0.0, direction="sideways")
