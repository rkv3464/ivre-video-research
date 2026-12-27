# Recorded test history — 2026-12-27

**Source-only, untrained research prototype; no weights or generated samples.** This report records earlier runs. No tests, installation or model execution were performed during release preparation.

## Latest recorded run

Command: `python -m unittest discover -s tests -v` in an isolated Python 3.12.14 environment (macOS x86_64). PyTorch was not installed; the attempt to obtain it was blocked by network-access restrictions. No inference about wheel availability is possible from that result.

| Outcome | Count |
|---|---:|
| Discovered | 25 |
| Passed | 20 |
| Skipped (PyTorch absent) | 5 |
| Failed | 0 |
| Errors | 0 |

Process exit code: 0. Elapsed test-suite time: 0.484 seconds.
The original, path-free console output of that last run is preserved in
[retest-unittest-output.txt](retest-unittest-output.txt).

Earlier recorded runs on Python 3.14.4 and Python 3.12.14 also discovered
25 tests each, with 20 passes and five skips and no failures or errors.
The earlier checks covered Python source syntax, synthetic fixture construction
and manifest validation (four clips: two train, one validation, one test),
request validation, CLI help, JSON parsing of all four schema files, and
Y4M serialization. These are historical results, not a fresh verification.

## Tests that passed in the latest run

Dependency-free tests cover configuration validation, strict JSON parsing,
manifest and split integrity, source-group leakage, duplicate directories,
rights attestations, path traversal and escaping symlinks, truncated or
missing frames, geometry mismatch, request constraints, UTF-8 token budgets,
palette features, CLI success/error, examples and basic Y4M serialization.
No external JSON Schema engine or video playback/transcode was tested.

## Model tests skipped

1. Forward diffusion identity and seeded DDIM sampling.
2. Gradient and optimizer parameter update.
3. Joint 3D model shape and temporal coupling.
4. Text, brand-style and palette conditioning sensitivity and the null mask.
5. End-to-end train, resume, evaluate and sample, including checksum.

**A skip is not a pass.** No forward pass, backward pass, actual training
step, checkpoint load or resume, generated sample, held-out model loss,
numerical convergence, GPU performance, or model quality was verified.
No defects were revealed by the tests that ran, and no model or test logic
was changed during release preparation.

The next technical step, when separately authorized, is to run all 25
tests with a compatible PyTorch environment, require zero skips, diagnose
and fix any failures, and rerun. Even a successful synthetic smoke test
would establish pipeline behavior only, not professional video quality.
