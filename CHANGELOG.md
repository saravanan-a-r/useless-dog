# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Full CC BY 4.0 legal text in `LICENSE`.
- Developer tooling: `Makefile`, `pyproject.toml` (pytest, ruff, coverage),
  `requirements-dev.txt`, `.editorconfig`, `.gitattributes`,
  `.pre-commit-config.yaml`.
- GitHub setup: CI workflow (lint, tests on Python 3.11/3.12, end-to-end
  pipeline smoke test), Dependabot, CODEOWNERS, issue forms and a pull request
  template.
- Project documentation: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, `CITATION.cff` and `docs/architecture.md`.

### Changed
- Rewrote `README.md`: verified quick start, accurate dataset split, model
  specification and known limitations.

### Fixed
- `data/dataset_generator.py` wrote to a hard-coded absolute path from the
  original author's machine; it now writes to `data/generated/` next to the
  script.
- Removed unused imports and variables flagged by ruff.

## Initial development

The initial code base: text preprocessor, hybrid word-level/WordPiece
tokenizer, from-scratch transformer encoder, synthetic dataset generator,
trainer, ONNX export script, Flask server, browser frontend and unit tests.
