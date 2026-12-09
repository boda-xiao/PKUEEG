# Code changelog

## Section 4.3 Figure 6 · OpenNeuro 1.0.4

- Reproduce the four-panel figure directly from the public participant-day
  comprehension TSV and the full TRF prediction CSV. See the
  [running guide](docs/RUNNING.md#behavior-neural-analysis-section-43) for
  dependencies and commands. The analysis is unchanged.
- Distinguish the initial OpenNeuro release (1.0.0) from the manuscript
  data snapshot for sections 4.3 and 4.4 (1.0.4).

## Section 4.4 retrieval · OpenNeuro 1.0.4

- Update the existing `code/speech_retrieval/run_experiment.py` entry point to
  verify the published EEG and feature files and train on envelope, wav2vec2
  and frame-level BERT. Interpolate the two 50-Hz inputs linearly to 100 Hz
  within each story; use the 100-Hz envelope unchanged.
- Include reference participant/group tables and a comparison command. Explicit
  legacy/custom configurations remain separate from the manuscript protocol.

## Initial companion-code publication - 2026-09-20

- Import the inspected local 20260909 release code, including later 20260919
  technical-validation and feature-extraction additions, without changing its
  scientific Python implementations or default experiment hyperparameters.
- Retain the existing `code/` layout, tests, provenance, lexical asset, model
  fingerprints, and component-specific notices.
- Add English repository documentation, data-download links, explicit-path
  run examples, a code-only upload policy, and OpenNeuro reverse-link text.
- Add an external retrieval-config helper and synthetic safety tests; word2vec
  remains opt-in and requires actual files.
- Clarify later local word2vec availability, missing executable MFA workflow,
  external models/behavioral input, and limitations of reproducibility claims.
- Retain the source CC0 declaration with explicit third-party asset exceptions.

This code publication does not upload data, alter the original local release,
change OpenNeuro 1.0.0, or rerun full scientific experiments. See
`docs/PUBLICATION_CHECKS.md` for the actual bounded checks performed.
