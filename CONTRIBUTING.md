# Contributing

Thanks for taking the time to contribute. This document explains how to get a
working development environment and what we expect from a change.

By participating you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
Security problems should be reported privately; see [SECURITY.md](SECURITY.md).

## Getting started

Python **3.11 or newer** is required (PyTorch 2.x and ONNX Runtime no longer
support older versions).

```bash
git clone https://github.com/saravanan-a-r/useless-dog.git
cd useless-dog

python3 -m venv .venv
source .venv/bin/activate

# Optional: CPU-only PyTorch is a much smaller download than the default wheel
pip install torch --index-url https://download.pytorch.org/whl/cpu

make install-dev     # runtime + dev dependencies
make hooks           # install the pre-commit hooks
make test            # should be green before you change anything
```

`make help` lists every developer command.

## Day-to-day workflow

1. Create a branch from `main` (`feat/<topic>`, `fix/<topic>`, `docs/<topic>`).
2. Make your change, with tests.
3. Run `make lint test` locally.
4. Open a pull request and fill in the template.

CI runs lint, the unit tests on Python 3.11 and 3.12, and an end-to-end smoke
test (dataset -> one training epoch -> ONNX export -> server probe). All of them
must pass before a change is merged.

## Commit messages

We use [Conventional Commits](https://www.conventionalcommits.org/):

```
type(scope): short imperative summary

Optional body explaining *why*, wrapped at ~72 columns.
```

* **type**: `feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `ci`
* **scope** (optional): `preprocessor`, `tokenizer`, `model`, `data`,
  `training`, `export`, `server`, `ui`

Examples from this repository:

```
feat(tokenizer): add hybrid tokenizer with unified vocab
test(preprocessor): add tests for each preprocessing step
```

## Areas that need extra care

The model, the tokenizer and the browser all have to agree with each other. A
change in one place often needs a matching change in another.

| If you change...                                   | You must also...                                                                                       |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `STOP_WORDS` / `KEEP_WORDS` / preprocessing rules  | Update the JavaScript copy between the `<text-pipeline>` markers in `static/index.html`; `tests/frontend` fails if it drifts. Add tests under `tests/preprocessor/`. |
| `preprocessor/*.json` (contractions, synonyms)     | Check the browser still behaves the same (it loads the exported copies from `hf_export/`).            |
| The word-level vocabulary (`tokenizer/word_level.json`) | Keep existing IDs stable (`tests/vocab/` enforces this), regenerate `vocab.json`, retrain, re-export and replace `demo/model.onnx`. |
| Model hyper-parameters (`training/config.py`)      | Keep `vocab_size` in sync with `tokenizer/vocab.json`, retrain, re-export, replace `demo/model.onnx`, update the docs. |
| The 9 output parameters                            | Update the dataset generator, `RegressionHead`, `config`, the frontend `PARAMS` and the `Dog` renderer, `demo/check_model.py`, and the docs. |
| The dataset generator                              | Keep it deterministic (it seeds `random` with 42) and keep the 80/10/10 stratified split.              |

Trained weights (`checkpoints/`), exported models (`hf_export/`) and generated
datasets (`data/generated/`) are intentionally **not** committed. Please do not
add them to a pull request. The one exception is `demo/model.onnx`, the model
the GitHub Pages demo serves; replace it only when the model really changes
(see [demo/README.md](demo/README.md)).

## Tests

```bash
make test        # unit tests (browser-parity tests need Node.js and are skipped without it)
make cov         # with a coverage report
make smoke       # data -> 1 epoch -> ONNX export (a few minutes on CPU)
```

Tests live under `tests/`, mirroring the package layout. New code should come
with tests; bug fixes should come with a test that fails without the fix.

## Code style

* `make lint` runs [ruff](https://docs.astral.sh/ruff/) with the rules in
  `pyproject.toml`.
* `.editorconfig` sets indentation and line endings; most editors pick it up
  automatically.
* Prefer small, focused pull requests over large mixed ones.
* Keep comments for the *why*; the code already says the *what*.

## Reporting bugs and requesting features

Use the issue templates. For bugs, include the exact text you typed, the output
you expected and the output you got.

## License

By contributing you agree that your contributions are licensed under the
project's [CC BY 4.0](LICENSE) license.
