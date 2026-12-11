# Contributing to Scorpion

Scorpion is an early research project. Contributions that improve correctness,
reproducibility, model compatibility, documentation, and evaluation are
welcome.

## Before opening a pull request

- Open an issue first for large changes or new editing methods.
- Keep changes focused and explain the behavior they add or change.
- Update documentation when command-line flags, supported models, data, or
  saved artifact formats change.
- Include concise reproduction steps for behavior changes in the pull request
  description. Automated test suites and test artifacts are not distributed in
  this repository.
- Do not commit model weights, personal data, credentials, private prompts, or
  generated checkpoints.
- Check the licensing and provenance of datasets and copied code. Include
  attribution where required.

## Development setup

Install PyTorch for your local hardware, then install the project and lint tool:

```bash
python -m pip install -e ".[lint,model,optimization]"
```

Run Ruff before submitting:

```bash
python -m ruff check .
```

Pull requests should describe the Python version, hardware backend, reproduction
steps, and whether model downloads or large artifacts are required.
