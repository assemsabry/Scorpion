# Contributing to Scorpion

Scorpion is an early research project. Contributions that improve correctness,
reproducibility, model compatibility, documentation, and evaluation are
welcome.

## Before opening a pull request

- Open an issue first for large changes or new editing methods.
- Keep changes focused and explain the behavior they add or change.
- Update documentation when command-line flags, supported models, data, or
  saved artifact formats change.
- Add or update tests for code changes and include the commands and results in
  the pull request description.
- Do not commit model weights, personal data, credentials, private prompts, or
  generated checkpoints.
- Check the licensing and provenance of datasets and copied code. Include
  attribution where required.

## Development setup

Install PyTorch for your local hardware, then install the project and developer
tools:

```bash
python -m pip install -e ".[dev,model,optimization]"
```

Run the test suite and linter before submitting:

```bash
python -m pytest
python -m ruff check .
```

Pull requests should describe the tested Python version, hardware backend, and
whether any model downloads or large artifacts are required.
