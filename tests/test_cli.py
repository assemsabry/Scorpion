import io
import sys
from types import SimpleNamespace

import pytest
from rich.console import Console

import scorpion.main as main
from scorpion.main import build_parser, run_terminal_dashboard


def test_terminal_ui_selects_model_and_starts_workflow(monkeypatch):
    select_values = iter(["model", "run", "safety"])

    class Prompt:
        def __init__(self, value):
            self.value = value

        def ask(self):
            return self.value

    class Choice:
        def __init__(self, title, value=None):
            self.title = title
            self.value = value

    def select(_prompt, choices):
        value = next(select_values)
        assert value in {choice.value for choice in choices}
        return Prompt(value)

    def text(prompt, default="", validate=None):
        value = "org/tiny-model" if "model path" in prompt else "0.4"
        assert validate is None or validate(value) is True
        return Prompt(value)

    def confirm(prompt, default=True):
        return Prompt(False if "before/after" in prompt else True)

    monkeypatch.setitem(
        sys.modules,
        "questionary",
        SimpleNamespace(
            Choice=Choice, select=select, text=text, confirm=confirm
        ),
    )
    args = build_parser().parse_args(["--ui"])

    selection = run_terminal_dashboard(Console(file=io.StringIO()), args)

    assert selection == ("org/tiny-model", "safety")
    assert args.ablation_strength == 0.4
    assert args.evaluate is False


def test_ui_ablation_strength_validator():
    from scorpion.main import _validate_ablation_strength

    assert _validate_ablation_strength("0.4") is True
    assert _validate_ablation_strength("1.1")
    assert _validate_ablation_strength("nan")


def test_refusal_profile_and_legacy_safety_strength_aliases():
    refusal = build_parser().parse_args(["model", "--profile", "refusal"])
    legacy = build_parser().parse_args(
        ["model", "--profile", "safety", "--safety-strength", "0.7"]
    )

    assert refusal.profile == legacy.profile == "safety"
    assert legacy.ablation_strength == 0.7


def test_cli_rejects_unsupported_quantization():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["model", "--quantization", "bnb_4bit"])


def test_ui_selection_overrides_configured_profile(tmp_path, monkeypatch):
    config = tmp_path / "config.toml"
    config.write_text('profile = "safety"\n', encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["scorpion", "--ui", "--config", str(config)],
    )
    observed = []

    def select_workflow(_console, args):
        assert args.profile == "safety"
        return "org/test-model", "identity"

    monkeypatch.setattr(main, "run_terminal_dashboard", select_workflow)
    monkeypatch.setattr(
        main,
        "run_identity",
        lambda args, model, _console: observed.append((args.profile, model)),
    )

    main.run()

    assert observed == [("identity", "org/test-model")]
