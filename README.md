# useless-dog

**Type a sentence, watch a dog react.** A tiny transformer (178,825 parameters),
trained from scratch with no pretrained weights, turns natural-language commands
such as *"make the dog very happy"* into nine continuous parameters that drive an
animated SVG German Shepherd. After the page has loaded, inference runs entirely
in the browser through ONNX Runtime Web.

**▶ Live demo: <https://saravanan-a-r.github.io/useless-dog/>** (no install,
nothing leaves your browser)

[![CI](https://github.com/saravanan-a-r/useless-dog/actions/workflows/ci.yml/badge.svg)](https://github.com/saravanan-a-r/useless-dog/actions/workflows/ci.yml)
[![Pages](https://github.com/saravanan-a-r/useless-dog/actions/workflows/pages.yml/badge.svg)](https://saravanan-a-r.github.io/useless-dog/)
[![License: CC BY 4.0](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Model 178,825 parameters](https://img.shields.io/badge/model-178%2C825%20params-informational.svg)
![Lint: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)

## Table of contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Model specification](#model-specification)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Development](#development)
- [Training results](#training-results)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [Security](#security)
- [License](#license)
- [Citation](#citation)

## Highlights

- **Small and self-contained.** A 3-layer, 4-head encoder with 64-dimensional
  embeddings. The checkpoint is about 0.7 MiB and the exported ONNX file about
  0.9 MB.
- **Stateful.** The dog's previous pose is fed to the model as an extra token, so
  relative commands ("a bit happier", "now calm down") work.
- **Custom text stack.** A rule-based preprocessor plus a hybrid tokenizer
  (word-level vocabulary with a WordPiece fallback), 1,155 tokens in total. No
  external tokenizer library.
- **Runs in the browser.** The exported model, vocabulary and rules are fetched
  once; every command after that is a local WASM call with no server round-trip.
- **Reproducible.** A seeded synthetic dataset generator (20,000 samples, 15
  categories), a trainer with early stopping, and an exporter with ONNX
  verification.
- **Tested.** 196 tests (including parity tests that run the browser's JavaScript text
  pipeline in Node and compare it with Python), plus a CI job that runs the whole pipeline
  (dataset, training, export, server) on every push.

## How it works

```mermaid
flowchart LR
    A["Raw text<br/>'make the dog very happy'"] --> B["TextPreprocessor<br/>lowercase, contractions,<br/>synonyms, stop words"]
    B --> C["HybridTokenizer<br/>word lookup + WordPiece fallback<br/>32 token IDs"]
    C --> D["DogEmotionModel<br/>embeddings + 3-layer transformer<br/>+ regression head"]
    P["Previous pose<br/>(9 floats)"] --> D
    D --> E["9 parameters"]
    E --> F["Animated SVG dog"]
    E -. "next previous pose" .-> P
```

1. **Preprocess** (`preprocessor/`): lowercase, expand contractions, strip
   punctuation, map synonyms (`furious` to `angry`, `doggo` to `dog`) and drop
   stop words while keeping the ones that change meaning (`not`, `very`,
   `never`, `more`, ...).
2. **Tokenise** (`tokenizer/`): look each word up in the word vocabulary; for
   unknown words fall back to WordPiece (`calmly` becomes `calm` + `##ly`).
   The result is `[START] ... [SEP] [END]` padded to 32 tokens.
3. **Predict** (`model/`): the previous pose is projected to an embedding and
   placed in front of the text tokens; three transformer layers mix them; a small
   head produces nine bounded values.
4. **Render** (`static/index.html`): the nine values drive a sitting German
   Shepherd drawn in SVG (mouth and jaw, brows, eyelids, pupils, ears, tail,
   tongue, blush, head tilt). Springs ease it from pose to pose, and extra body
   language (breathing, panting, trembling, a lowered head) is derived from the
   same nine numbers. The dog follows the cursor with its eyes, and clicking it
   gives it a pat.

A worked example from this repository's code:

| Stage | Result |
| --- | --- |
| Input | `Don't make the doggo FURIOUS please!` |
| Preprocessed | `['not', 'make', 'dog', 'angry']` |
| Token IDs | `[2, 210, 101, 221, 7, 4, 3, 0, 0, ...]` (length 32) |
| Output | nine floats, one per parameter (see [Model specification](#model-specification)) |

For a deeper walk-through (tensor shapes, parameter budget, training, export)
read [docs/architecture.md](docs/architecture.md).

## Quick start

### Prerequisites

- Python **3.11 or newer**
- `git`, and `make` (optional, only for the shortcuts)
- A modern browser with WebAssembly support and internet access (the page loads
  `onnxruntime-web` from the jsDelivr CDN)
- Node.js (optional), only needed for the browser-parity tests

### 1. Install

```bash
git clone https://github.com/saravanan-a-r/useless-dog.git
cd useless-dog

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Optional: the CPU-only PyTorch wheel is a much smaller download
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt    # or: make install
```

### 2. Run the tests

```bash
pip install -r requirements-dev.txt
make test                          # or: python -m pytest
```

### 3. Create the dataset, train and export

Trained weights, exported models and generated datasets are **not** stored in
git, so you build them locally. Run every command from the repository root.

```bash
python -m data.dataset_generator   # writes data/generated/{train,val,test}.json   (~2 s)
python -m training.trainer         # writes checkpoints/best_model.pt              (see below)
python export_to_hf.py --verify    # writes hf_export/model.onnx and assets        (a few seconds)
```

Training runs for up to 100 epochs and stops early if the validation loss does
not improve for 15 epochs. On the 4-thread CPU used to verify these
instructions an epoch took about 17 seconds. To check that the whole pipeline
works quickly, run `make smoke` (a single training epoch).

### 4. Start the demo

```bash
python server.py                   # or: make serve
# open http://localhost:7860        (change the port with PORT=8000 python server.py)
```

Type a command such as `make the dog happy`, `now make him sleepy` or
`don't look so angry`, and press Enter.

> `server.py` loads `checkpoints/best_model.pt` at start-up (for its optional
> `/predict` endpoint) and serves the browser assets from `hf_export/`, so both
> steps above must have been run first.

To try the page without training anything, use the
[live demo](https://saravanan-a-r.github.io/useless-dog/). It is the same
`static/index.html`, published to GitHub Pages together with the trained model
in `demo/model.onnx` (see [Live demo](#live-demo-github-pages) below).

## Usage

### From Python (PyTorch)

```python
import torch

from model.dog_model import DogEmotionModel
from preprocessor.preprocessor import TextPreprocessor
from tokenizer.hybrid_tokenizer import HybridTokenizer
from tokenizer.word_tokenizer import WordTokenizer
from tokenizer.wordpiece_tokenizer import WordPieceTokenizer

preprocessor = TextPreprocessor()
wordpiece = WordPieceTokenizer()
wordpiece.load()
tokenizer = HybridTokenizer(WordTokenizer(), wordpiece, max_seq_len=32)

model = DogEmotionModel.load("checkpoints/best_model.pt")
model.eval()

NEUTRAL = [0.0, 0.0, 0.5, 0.5, 0.0, 0.3, 0.0, 0.0, 0.0]
state = NEUTRAL


def say(text: str) -> dict:
    """Run one command and remember the resulting pose for the next one."""
    global state
    words = preprocessor.preprocess(text)
    encoded = tokenizer.encode(" ".join(words) or "neutral")
    params = model.predict(
        torch.tensor([encoded["input_ids"]]),
        torch.tensor([encoded["attention_mask"]]),
        torch.tensor([state], dtype=torch.float32),
    )
    state = list(params.values())
    return params


print(say("make the dog very happy"))
print(say("now make him sleepy"))
```

Example output (the values come from one training run and will differ slightly
from run to run, because training is not seeded):

```text
{'mouth': 0.9167, 'eyebrow': 0.5255, 'eyelid': 0.5427, 'pupil': 0.7988, 'ear': 0.5236, 'tail': 0.9706, 'tongue': 0.9439, 'blush': 0.6991, 'tilt': 0.4941}
{'mouth': 0.1032, 'eyebrow': 0.2975, 'eyelid': 0.8911, 'pupil': 0.2889, 'ear': 0.6069, 'tail': 0.0317, 'tongue': 0.0013, 'blush': 0.0049, 'tilt': -0.1372}
```

The second command starts from the pose produced by the first, which is why the
model can interpret relative phrasing.

### From Python (ONNX Runtime)

After `python export_to_hf.py`, the exported model can be used without PyTorch at
inference time (`pip install onnxruntime numpy`). It takes exactly the same three
inputs:

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("hf_export/model.onnx", providers=["CPUExecutionProvider"])

# `preprocessor`, `tokenizer` and `NEUTRAL` as defined above
words = preprocessor.preprocess("make the dog very happy")
encoded = tokenizer.encode(" ".join(words) or "neutral")

(params,) = session.run(["params"], {
    "input_ids":      np.array([encoded["input_ids"]], dtype=np.int64),
    "attention_mask": np.array([encoded["attention_mask"]], dtype=np.int64),
    "previous_state": np.array([NEUTRAL], dtype=np.float32),
})
names = ["mouth", "eyebrow", "eyelid", "pupil", "ear", "tail", "tongue", "blush", "tilt"]
print({name: round(float(value), 4) for name, value in zip(names, params[0])})
```

### HTTP endpoints (`server.py`)

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | The demo page (`static/index.html`). |
| `GET` | `/hf_export/<path>` | Files from `hf_export/` (model, vocabulary, rules). |
| `POST` | `/predict` | Run the PyTorch model. Body: `{"text": "make the dog happy"}`. Returns `{"params": {...}, "processed": "make dog happy"}`. `400` if the text is empty. |
| `POST` | `/reset` | Reset the server-side pose to neutral. |

The browser demo does not call `/predict` or `/reset`; it runs the ONNX model
locally and keeps its own pose. The server-side pose is a single global shared
by all clients, so the endpoints are meant for local experiments.

```bash
curl -s -X POST http://localhost:7860/predict \
     -H 'Content-Type: application/json' \
     -d '{"text": "make the dog happy"}'
```

## Model specification

**Inputs**

| Name | Type | Shape | Description |
| --- | --- | --- | --- |
| `input_ids` | int64 | `(batch, 32)` | Token IDs: `[START]`, content, `[SEP]`, `[END]`, then `[PAD]`. |
| `attention_mask` | int64 | `(batch, 32)` | `1` for real tokens, `0` for padding. |
| `previous_state` | float32 | `(batch, 9)` | The dog's current pose. |

**Output**: `params`, float32 `(batch, 9)`.

| # | Parameter | Range | Meaning |
| --- | --- | --- | --- |
| 0 | `mouth` | [-1, 1] | -1 deep frown, 1 big smile |
| 1 | `eyebrow` | [-1, 1] | -1 angry / furrowed, 1 raised / worried |
| 2 | `eyelid` | [0, 1] | 0 fully open, 1 fully closed |
| 3 | `pupil` | [0, 1] | 0 constricted, 1 dilated |
| 4 | `ear` | [-1, 1] | -1 perked / alert, 1 droopy / sad |
| 5 | `tail` | [0, 1] | 0 still, 1 wagging fast |
| 6 | `tongue` | [0, 1] | 0 hidden, 1 fully out |
| 7 | `blush` | [0, 1] | 0 none, 1 visible |
| 8 | `tilt` | [-1, 1] | -1 tilt left, 1 tilt right |

Neutral pose: `[0.0, 0.0, 0.5, 0.5, 0.0, 0.3, 0.0, 0.0, 0.0]`.

**Architecture**

| Property | Value |
| --- | --- |
| Parameters | 178,825 (embeddings 76,608, encoder 99,840, head 2,377) |
| Vocabulary | 1,155 tokens (233 word-level incl. 5 special, 922 WordPiece) |
| Sequence length | 32 text tokens + 1 state token |
| Embedding dimension | 64 |
| Layers / heads | 3 / 4 (head size 16) |
| Feed-forward | 64 to 128 to 64, SiLU |
| Normalisation / dropout | post-norm LayerNorm / 0.1 |
| Head | mean pool, Linear 64-32, SiLU, Linear 32-9, Tanh, rescale 5 outputs to [0, 1] |
| ONNX | opset 18, dynamic batch axis, single file |

## Configuration

All training and model hyper-parameters live in `training/config.py`.

| Key | Default | Description |
| --- | --- | --- |
| `vocab_size` | `1155` | Must match `tokenizer/vocab.json`. |
| `embed_dim` / `num_heads` / `num_layers` / `ff_dim` | `64` / `4` / `3` / `128` | Transformer size. |
| `max_seq_len` | `32` | Tokens per command (including `[START]`, `[SEP]`, `[END]`). |
| `state_dim` | `9` | Number of output parameters / pose size. |
| `dropout` | `0.1` | Applied in embeddings, attention, feed-forward and head. |
| `batch_size` | `64` | |
| `learning_rate` / `weight_decay` | `3e-4` / `1e-4` | AdamW. |
| `epochs` / `patience` | `100` / `15` | Maximum epochs / early-stopping patience. |
| `warmup_steps` | `200` | Linear warm-up before cosine decay. |
| `param_weights` | `[2.0, 1.5, 1, 1, 1, 1, 1, 0.8, 0.8]` | Per-parameter loss weights (mouth, eyebrow, ..., tilt). |
| `train_data` / `val_data` | `data/generated/{train,val}.json` | Dataset paths. |
| `best_model` / `log_file` | `checkpoints/best_model.pt` / `checkpoints/training_log.json` | Outputs. |

The demo server reads one environment variable: `PORT` (default `7860`).

You can override settings without editing the file:

```python
from training.config import CONFIG
from training.trainer import Trainer

Trainer({**CONFIG, "epochs": 5, "batch_size": 32}).train()
```

## Project structure

```text
.
├── .github/                    CI workflow, Dependabot, CODEOWNERS, issue and PR templates
├── data/
│   ├── dataset_generator.py    Synthetic dataset generator (15 categories, 20,000 samples)
│   └── dataset_generator.md    Design notes for the generator
├── demo/
│   ├── model.onnx              Trained model used by the GitHub Pages demo
│   ├── check_model.py          Sanity check run before every Pages deploy
│   └── README.md               Where the model comes from and how to refresh it
├── docs/
│   └── architecture.md         In-depth architecture document
├── model/                      Transformer, written from scratch in PyTorch
│   ├── dog_model.py            DogEmotionModel: embeddings + encoder + head, save/load/ONNX
│   ├── embeddings.py           Token, positional and state embeddings
│   ├── positional_encoding.py  Learned positional embedding
│   ├── transformer.py          Multi-head attention, feed-forward, encoder stack
│   └── regression_head.py      Pooling, MLP, Tanh and range rescaling
├── preprocessor/
│   ├── preprocessor.py         TextPreprocessor
│   ├── contractions.json       Contraction expansion map
│   └── synonym_map.json        Domain synonym map (5 groups)
├── tokenizer/
│   ├── word_tokenizer.py       Word-level lookup
│   ├── wordpiece_tokenizer.py  WordPiece trained from scratch
│   ├── wordpiece_corpus.py     Builds the WordPiece training corpus
│   ├── hybrid_tokenizer.py     Combines both into one vocabulary and pads sequences
│   └── *.json, *.txt           Vocabularies and corpus
├── training/
│   ├── config.py               Hyper-parameters
│   └── trainer.py              Training loop, scheduler, early stopping
├── static/index.html           Frontend: SVG scene, JS pipeline, ONNX Runtime Web
├── tests/                      pytest suite (model, preprocessor, tokenizer, vocab)
├── export_to_hf.py             Checkpoint to ONNX plus packaged assets in hf_export/
├── server.py                   Flask server
├── Makefile                    Developer shortcuts (run `make help`)
├── pyproject.toml              pytest, ruff and coverage settings
├── requirements.txt            Runtime dependencies
├── requirements-dev.txt        Test and lint dependencies
└── LICENSE, CITATION.cff, CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md, CHANGELOG.md

Generated locally, not in git:   checkpoints/   hf_export/   data/generated/
```

## Development

```bash
make install-dev    # runtime + dev dependencies
make hooks          # install pre-commit hooks (ruff and file hygiene)
make lint           # ruff
make test           # 196 tests (the 7 browser-parity tests need Node.js)
make cov            # tests with a coverage report
make smoke          # dataset -> 1 epoch -> ONNX export
make help           # everything else
```

**Tests** (`tests/`): 63 for the model, 85 for the preprocessor, 27 for the
tokenizer, 14 for the vocabulary (unique, contiguous IDs; stable word-level
IDs; WordPiece offset; special tokens) and 7 for the frontend.

The frontend tests (`tests/frontend/`) extract the text pipeline from
`static/index.html`, run it in Node.js and require it to produce exactly the same
cleaned text, token IDs and attention masks as the Python pipeline on more than
3,000 generated sentences (they are skipped if Node.js is not installed). This
keeps the browser in sync with the pipeline the model was trained on.

The trainer, the WordPiece training routine and the rendering/animation code are
not unit-tested; the CI pipeline job covers the trainer, exporter and server end
to end.

**Continuous integration** (`.github/workflows/ci.yml`) runs on every push to
`main` and on pull requests:

| Job | What it does |
| --- | --- |
| Lint | `ruff check .` |
| Tests | `pytest` with coverage on Python 3.11 and 3.12 |
| Pipeline smoke test | dataset generation, one training epoch, ONNX export with verification, then starts the server and probes `/`, the model file and `/predict` |

### Live demo (GitHub Pages)

`.github/workflows/pages.yml` publishes the demo to
<https://saravanan-a-r.github.io/useless-dog/> whenever `static/index.html`,
`demo/`, the tokenizer or preprocessor JSON files change on `main` (or when run
by hand from the Actions tab). It runs `demo/check_model.py`, then copies the
page, `demo/model.onnx` and the five JSON files into the same `hf_export/`
layout that `server.py` serves, so the page works unchanged in both places.

One-time setup on a fork: *Settings → Pages → Build and deployment → Source:
GitHub Actions*. To publish a retrained model, copy the new
`hf_export/model.onnx` over `demo/model.onnx` (see [demo/README.md](demo/README.md)).

Dependabot keeps the pip dependencies and the GitHub Actions up to date.

If you change the vocabulary, preprocessing rules or output parameters, read the
checklist in [CONTRIBUTING.md](CONTRIBUTING.md#areas-that-need-extra-care): the
Python and browser implementations must stay in sync and the model must be
retrained.

## Training results

Dataset: 20,000 synthetic samples, split 80/10/10 stratified by category into
**16,000 train / 2,000 validation / 2,000 test**. Loss: weighted MSE (mouth x2.0,
eyebrow x1.5, blush and tilt x0.8, the rest x1.0).

Results of a full run of the unmodified code in this repository
(`python -m data.dataset_generator && python -m training.trainer`, CPU, 100
epochs, no early stop triggered). Your numbers will differ slightly because
training is not seeded.

| Epoch | Train loss | Validation loss |
| ---: | ---: | ---: |
| 1 | 0.1890 | 0.1228 |
| 10 | 0.0319 | 0.0231 |
| 25 | 0.0182 | 0.0121 |
| 50 | 0.0114 | 0.0071 |
| 75 | 0.0095 | 0.0058 |
| **94 (best)** | 0.0092 | **0.0056** |
| 100 | 0.0090 | 0.0057 |

Validation loss stays below training loss throughout (dropout is active only
during training) and plateaus near 0.0056 as the cosine schedule decays, so the
178K-parameter model shows no sign of over-fitting the 16,000 training samples. The per-epoch history is written to
`checkpoints/training_log.json`.

The repository has no evaluation script for the 2,000-sample test split. As a
one-off check, running the best checkpoint of this run over
`data/generated/test.json` with the training loss gave a weighted MSE of 0.0056,
matching validation, and a mean absolute error per parameter between 0.035
(tongue, blush) and 0.048 (ear) on parameters that span a range of 1 or 2.

## Known limitations

- **Padding is part of the pooled average.** Attention ignores padding but the
  final mean pool does not.
- **`server.py` needs both `checkpoints/` and `hf_export/`** even though the
  browser demo only needs the latter.
- **Unknown words** that cannot be segmented become `[UNK]` and carry no meaning.
- **Synthetic training data.** The model understands the phrasing the generator
  produces and reasonable variations of it, not arbitrary English.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `FileNotFoundError: checkpoints/best_model.pt` when starting the server | The model has not been trained yet. Run `python -m training.trainer`. |
| `FileNotFoundError: data/generated/train.json` when training | Run `python -m data.dataset_generator` first. |
| Browser shows "Model load failed" | `hf_export/` is missing. Run `python export_to_hf.py`. |
| The live demo URL shows a 404, or the *Pages* workflow fails at `configure-pages` | GitHub Pages is not enabled for the repository. Open *Settings → Pages* and set *Source* to *GitHub Actions*, then re-run the workflow from the Actions tab. |
| The page never leaves "Loading model..." | The browser could not reach the jsDelivr CDN for `onnxruntime-web`, or WebAssembly is disabled. |
| `ModuleNotFoundError` when running a script | Run commands from the repository root, using `python -m ...` for packages. |
| Training is much slower than expected on a many-core machine | The model is tiny, so too many threads mostly adds overhead. Limit them, e.g. `OMP_NUM_THREADS=4 python -m training.trainer`. |
| `Address already in use` | Pick another port: `PORT=8000 python server.py`. |

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md) first. Notable changes are recorded in
[CHANGELOG.md](CHANGELOG.md).

## Security

Please report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

## License

This work is licensed under the
[Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
You are free to share and adapt it for any purpose, including commercially, as
long as you give appropriate credit, provide a link to the license, and indicate
if changes were made. The full legal text is in [LICENSE](LICENSE).

Suggested attribution: *"useless-dog" by Saravanan Arjuna Ravi, licensed under
CC BY 4.0.*

## Citation

GitHub's **Cite this repository** button is generated from [CITATION.cff](CITATION.cff).
For BibTeX:

```bibtex
@misc{arjunaravi2026uselessdog,
  author       = {Arjuna Ravi, Saravanan},
  title        = {useless-dog: Natural Language to an Animated German Shepherd via a Tiny Transformer},
  year         = {2026},
  howpublished = {\url{https://github.com/saravanan-a-r/useless-dog}}
}
```
