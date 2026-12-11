# Security policy

## Scope

Scorpion is a local research tool for editing language model weights. It is not
a hosted service and does not claim to provide security or safety guarantees
for edited models.

## Reporting a vulnerability

Please do not report exploitable security issues in public issue threads. Use
GitHub's private vulnerability reporting for this repository when available.
Include the affected version or commit, impact, and a minimal reproduction.
Avoid including real credentials, private model data, or user information.

If private reporting is unavailable, contact the repository owner through a
verified channel listed on the GitHub profile. Do not send sensitive details to
unverified addresses.

## Model and artifact risks

Only load model repositories and local files you trust. Enabling
`--trust-remote-code` executes code supplied by the model repository. Treat
edited checkpoints and exported adapters as executable model artifacts, keep
the original weights, and review provenance before sharing them.
