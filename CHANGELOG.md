# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Live demo on GitHub Pages (<https://saravanan-a-r.github.io/useless-dog/>),
  published by `.github/workflows/pages.yml` from `static/index.html` and the
  trained model in `demo/model.onnx`, after a sanity check
  (`demo/check_model.py`).
- Full CC BY 4.0 legal text in `LICENSE`.
- Developer tooling: `Makefile`, `pyproject.toml` (pytest, ruff, coverage),
  `requirements-dev.txt`, `.editorconfig`, `.gitattributes`,
  `.pre-commit-config.yaml`.
- GitHub setup: CI workflow (lint, tests on Python 3.11/3.12, end-to-end
  pipeline smoke test), Dependabot, CODEOWNERS, issue forms and a pull request
  template.
- Browser-parity tests (`tests/frontend/`) that run the frontend's text pipeline
  in Node.js and compare it with the Python pipeline.
- Project documentation: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, `CITATION.cff` and `docs/architecture.md`.

### Changed
- Redesigned the demo page: a full-body German Shepherd sitting in a meadow,
  spring-based easing between poses, a wagging tail, panting, blinking, eye
  contact with the cursor and a pat on click, mood-based effects (hearts,
  sparkles, "z"s, a sweat drop), suggestion chips and a responsive panel.
  Respects `prefers-reduced-motion`.
- The page loads its model and vocabularies with relative paths, so it works
  both from `server.py` and from a sub-path such as GitHub Pages.
- Rewrote `README.md`: verified quick start, accurate dataset split, model
  specification and known limitations.

### Fixed
- Browser and Python tokenisation disagreed for about 5% of sentences. The
  frontend segmented unknown words against the merged vocabulary instead of
  `wordpiece_vocab.json`, applied contractions in file order instead of longest
  first (so `can't` became `not`), and looked words up on `Object.prototype`.
  The browser now matches the Python pipeline exactly.
- `data/dataset_generator.py` wrote to a hard-coded absolute path from the
  original author's machine; it now writes to `data/generated/` next to the
  script.
- Removed unused imports and variables flagged by ruff.

## Initial development

The initial code base: text preprocessor, hybrid word-level/WordPiece
tokenizer, from-scratch transformer encoder, synthetic dataset generator,
trainer, ONNX export script, Flask server, browser frontend and unit tests.
