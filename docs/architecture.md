# Architecture

This document describes how `useless-dog` is put together: the offline
pipeline that produces the model, the online pipeline that runs in the browser,
and the model itself. For installation and day-to-day commands see the
[README](../README.md).

- [1. System overview](#1-system-overview)
- [2. Inference pipeline](#2-inference-pipeline)
- [3. The model](#3-the-model)
- [4. Training](#4-training)
- [5. Synthetic dataset](#5-synthetic-dataset)
- [6. Export and browser runtime](#6-export-and-browser-runtime)
- [7. Design decisions](#7-design-decisions)
- [8. Known limitations](#8-known-limitations)

## 1. System overview

There are two separate lifecycles. Everything on the left runs once, offline, in
Python. Everything on the right runs on every keystroke, in the browser.

```mermaid
flowchart LR
    subgraph offline["Offline (Python)"]
        direction TB
        G["data/dataset_generator.py<br/>20,000 synthetic samples"] --> T["training/trainer.py<br/>AdamW, weighted MSE"]
        T --> C[("checkpoints/best_model.pt")]
        C --> E["export_to_hf.py"]
        E --> X[("hf_export/<br/>model.onnx + tokenizer + preprocessor JSON")]
    end

    subgraph online["Online (browser)"]
        direction TB
        U["Text input"] --> P["preprocess()"]
        P --> K["encode to token IDs"]
        K --> O["ONNX Runtime Web<br/>(WASM)"]
        O --> S["9 floats"]
        S --> D["SVG dog + HUD"]
        S -. "previous_state" .-> O
    end

    X -- "served by server.py" --> online
```

| Component | Location | Responsibility |
| --- | --- | --- |
| Preprocessor | `preprocessor/` | Normalise raw text (case, contractions, punctuation, synonyms, stop words). |
| Tokenizer | `tokenizer/` | Map words to integer IDs: word-level lookup with a WordPiece fallback. |
| Model | `model/` | Transformer encoder that maps `(tokens, previous pose)` to the next pose. |
| Dataset generator | `data/` | Produce labelled `(text, previous_state, target_params)` samples. |
| Trainer | `training/` | Train, validate, checkpoint, early-stop. |
| Exporter | `export_to_hf.py` | PyTorch checkpoint to a single-file ONNX model plus the JSON assets. |
| Frontend | `static/index.html` | Re-implements preprocessing and tokenisation in JavaScript, runs ONNX, draws the dog. |
| Server | `server.py` | Serves the static page and the exported files; also exposes a PyTorch `/predict`. |

## 2. Inference pipeline

A single command goes through four stages. These are real outputs of this
repository's code:

```text
"Don't make the doggo FURIOUS please!"
        |  1. TextPreprocessor
        v
['not', 'make', 'dog', 'angry']
        |  2. HybridTokenizer
        v
[2, 210, 101, 221, 7, 4, 3, 0, 0, ... 0]      (length 32)
 ^                      ^  ^
 [START]            [SEP] [END]               then [PAD] up to 32
        |  3. DogEmotionModel  (+ the previous 9 floats)
        v
[mouth, eyebrow, eyelid, pupil, ear, tail, tongue, blush, tilt]
        |  4. updateDog()
        v
SVG transforms and attributes
```

### 2.1 Preprocessing (`preprocessor/preprocessor.py`)

Steps, in order:

1. Lowercase.
2. Expand contractions using `contractions.json` (51 entries), longest match
   first.
3. Strip punctuation.
4. Collapse whitespace.
5. Apply synonyms from `synonym_map.json` (176 entries in 5 groups: emotions,
   actions, body parts, subjects, intensity), e.g. `furious -> angry`,
   `doggo -> dog`.
6. Remove stop words (`the`, `please`, `you`, ...) **except** a keep-list that
   changes meaning: `not`, `no`, `never`, `very`, `more`, `less`, `slightly`,
   `too`, `but`, `and`, `now`, `also`, `stop`, `reset`.

If nothing is left the text becomes `"neutral"`.

### 2.2 Tokenisation (`tokenizer/`)

The vocabulary has **1,155 tokens**:

| ID range | Source | Count |
| --- | --- | --- |
| `0 - 4` | Special tokens `[PAD] [UNK] [START] [END] [SEP]` | 5 |
| `5 - 232` | Word-level vocabulary (`word_level.json`) | 228 |
| `233 - 1154` | WordPiece-only tokens, offset by the word vocabulary size | 922 |

(The word-level file holds 233 entries including the five special tokens.)

Encoding a word:

1. If the word is in the word-level vocabulary, use its ID.
2. Otherwise segment it with the WordPiece tokenizer (greedy longest match,
   `##` marks continuation pieces) and map each piece through the unified
   vocabulary. For example `calmly -> calm + ##ly`.
3. If a word cannot be segmented at all it becomes `[UNK]`.

The sequence is always `[START] <up to 29 content tokens> [SEP] [END]`, padded
with `[PAD]` to `max_seq_len = 32`. An `attention_mask` marks real tokens (1)
and padding (0).

The WordPiece vocabulary (1,000 entries) is trained from scratch on a corpus
derived from the word vocabulary plus common English inflections
(`tokenizer/wordpiece_corpus.py`).

## 3. The model

`DogEmotionModel` (`model/dog_model.py`) is a small **encoder-only transformer**
with three parts.

```mermaid
flowchart TB
    ids["input_ids (B, 32)"] --> tok["Token embedding<br/>1155 x 64"]
    ids --> pos["Learned positional embedding<br/>32 x 64"]
    tok --> add(("+"))
    pos --> add
    state["previous_state (B, 9)"] --> proj["Linear 9 -> 64"]
    proj --> cat["Concatenate<br/>state token first"]
    add --> cat
    cat --> enc["3 x TransformerEncoderLayer<br/>(B, 33, 64)"]
    mask["attention_mask (B, 32)"] -. "padding masked" .-> enc
    enc --> pool["Mean over the 33 positions<br/>(B, 64)"]
    pool --> mlp["Linear 64 -> 32, SiLU, Dropout<br/>Linear 32 -> 9, Tanh"]
    mlp --> rescale["Rescale 5 of the 9 outputs<br/>(x + 1) / 2"]
    rescale --> out["params (B, 9)"]
```

### 3.1 Embeddings (`model/embeddings.py`)

* **Token embedding**: `nn.Embedding(1155, 64, padding_idx=0)`.
* **Positional embedding**: learned, `nn.Embedding(32, 64)`, added to the token
  embeddings (not sinusoidal).
* **State embedding**: `nn.Linear(9, 64)`. The previous dog pose becomes one
  extra vector placed at position 0.

The encoder therefore sees **33 vectors**: one state vector followed by 32 text
positions. The state vector has no positional embedding; its position is
implicit.

### 3.2 Encoder (`model/transformer.py`)

Each of the 3 layers is a standard post-norm block:

```text
x = LayerNorm(x + Dropout(MultiHeadSelfAttention(x, mask)))
x = LayerNorm(x + Dropout(FeedForward(x)))
```

* **Self-attention**: 4 heads of size 16, bidirectional (no causal mask),
  scaled dot-product, attention-weight dropout. Padding positions are masked
  with `-inf` before the softmax; the state token is never masked.
* **Feed-forward**: `Linear(64 -> 128)`, SiLU, Dropout, `Linear(128 -> 64)`.
* **Dropout**: 0.1 throughout.

Because the state token participates in attention, every text token can
condition on the current pose, and the state token can read the whole command.
That is what makes commands such as "a bit happier" or "now calm down"
meaningful.

### 3.3 Regression head (`model/regression_head.py`)

1. Mean-pool the 33 vectors into one 64-dimensional vector.
2. `Linear(64 -> 32)`, SiLU, Dropout.
3. `Linear(32 -> 9)`, Tanh, so every output is in (-1, 1).
4. For the five parameters whose natural range is `[0, 1]` (eyelid, pupil,
   tail, tongue, blush) apply `(x + 1) / 2`.

### 3.4 Output parameters

| # | Name | Range | Meaning | Rendered by |
| --- | --- | --- | --- | --- |
| 0 | `mouth` | [-1, 1] | frown to smile | lip corners, jaw opening, happy squint |
| 1 | `eyebrow` | [-1, 1] | furrowed to raised | tan brow spots, eyelid slant |
| 2 | `eyelid` | [0, 1] | open to closed | upper eyelid position |
| 3 | `pupil` | [0, 1] | small to dilated | pupil radius |
| 4 | `ear` | [-1, 1] | perked to droopy | ear rotation (up to 52 degrees outwards) and length |
| 5 | `tail` | [0, 1] | still to fast wag | tail height, wag speed and amplitude |
| 6 | `tongue` | [0, 1] | hidden to out | jaw opening, tongue length, panting |
| 7 | `blush` | [0, 1] | none to visible | cheek blush, floating hearts |
| 8 | `tilt` | [-1, 1] | left to right | head rotation (+/- 16 degrees) |

The page eases between poses with one damped spring per parameter, so a new
output blends in over roughly half a second instead of jumping. On top of the
nine values it adds body language that is derived from them, not predicted:
breathing and hopping (energy), a lowered head (sad), nodding and "z"
particles (sleepy), bared teeth and a wrinkled nose (angry), trembling and a
sweat drop (scared). Blinks, ear twitches, sniffs and eye contact with the
cursor are idle animation. Clicking the dog pats it; that is a short local
reaction and does not change `previous_state`.

Neutral pose: `[0.0, 0.0, 0.5, 0.5, 0.0, 0.3, 0.0, 0.0, 0.0]`.

### 3.5 Parameter budget (178,825 in total)

| Block | Parameters |
| --- | --- |
| Token embedding (1155 x 64) | 73,920 |
| Positional embedding (32 x 64) | 2,048 |
| State projection (9 x 64 + 64) | 640 |
| **Embeddings subtotal** | **76,608** |
| Per encoder layer: attention 16,448 + feed-forward 16,576 + 2 LayerNorms 256 | 33,280 |
| **Encoder subtotal (3 layers)** | **99,840** |
| Head: 64 x 32 + 32, then 32 x 9 + 9 | 2,377 |
| **Total** | **178,825** |

The checkpoint is about 0.70 MiB and the exported ONNX file about 879 KiB.

## 4. Training

Implemented in `training/trainer.py`; all hyper-parameters are in
`training/config.py`.

| Setting | Value |
| --- | --- |
| Optimiser | AdamW, lr `3e-4`, weight decay `1e-4` |
| Batch size | 64 |
| Max epochs | 100 |
| LR schedule | 200 linear warm-up steps, then cosine decay to 0 |
| Gradient clipping | global norm 1.0 |
| Loss | weighted MSE over the 9 outputs |
| Loss weights | mouth 2.0, eyebrow 1.5, eyelid/pupil/ear/tail/tongue 1.0, blush 0.8, tilt 0.8 |
| Model selection | best validation loss is checkpointed to `checkpoints/best_model.pt` |
| Early stopping | stop after 15 epochs without improvement |
| Log | per-epoch losses in `checkpoints/training_log.json` |

Mouth and eyebrow carry the most weight because they change the dog's
expression the most visibly.

## 5. Synthetic dataset

There is no human-labelled data. `data/dataset_generator.py` builds
`(input_text, previous_state, target_params)` triples from emotion presets,
phrase templates, intensity modifiers and per-parameter edits. It is
deterministic (`random.seed(42)`), validates every sample, and performs a
stratified 80/10/10 split.

| Category | Samples | Category | Samples |
| --- | ---: | --- | ---: |
| `pure_preset` | 2,800 | `multi_feature` | 1,400 |
| `intensity_preset` | 2,400 | `blend_emotion` | 1,400 |
| `extended_emotion` | 1,000 | `narrative` | 1,000 |
| `single_feature` | 1,800 | `reset` | 600 |
| `feature_intensity` | 1,400 | `hold_partial` | 800 |
| `direct_value` | 1,000 | `tilt_only` | 600 |
| `relative_delta` | 1,800 | `affectionate` | 800 |
| `negation` | 1,200 | **Total** | **20,000** |

Split: **16,000 train / 2,000 validation / 2,000 test**. Each JSON record has
`id`, `category`, `input_text`, `previous_state`, `target_params` and
`metadata`. Design notes are in [`data/dataset_generator.md`](../data/dataset_generator.md).

## 6. Export and browser runtime

`export_to_hf.py` loads the checkpoint and writes a self-contained package:

```text
hf_export/
  model.onnx                  single file, opset 18, dynamic batch axis
  config.json                 architecture + parameter metadata
  README.md                   model card
  tokenizer/                  vocab.json, word_level.json, wordpiece_vocab.json, tokenizer_config.json
  preprocessor/               contractions.json, synonym_map.json
```

ONNX interface:

| Name | Direction | Type and shape |
| --- | --- | --- |
| `input_ids` | in | int64 `(batch, 32)` |
| `attention_mask` | in | int64 `(batch, 32)` |
| `previous_state` | in | float32 `(batch, 9)` |
| `params` | out | float32 `(batch, 9)` |

`--verify` runs one forward pass through ONNX Runtime as a sanity check.

The same page is published to GitHub Pages by `.github/workflows/pages.yml`,
which places `demo/model.onnx` and the tokenizer/preprocessor JSON files in the
`hf_export/` layout next to it. All asset paths in the page are relative, so it
behaves identically under `server.py` and under the Pages sub-path.

On page load `static/index.html`:

1. loads `onnxruntime-web@1.20.1` from the jsDelivr CDN,
2. fetches `vocab.json`, `word_level.json`, `wordpiece_vocab.json`,
   `contractions.json` and `synonym_map.json` plus `model.onnx` from
   `hf_export/` (relative to the page),
3. creates a WASM inference session and enables the input box.

The preprocessing and tokenisation code lives between the `<text-pipeline>`
markers in `static/index.html`. It is a hand-written copy of the Python
implementation, so `tests/frontend/` runs it in Node.js and requires identical
output (cleaned text, token IDs and attention masks) on more than 3,000
sentences. In particular unknown words are segmented against
`wordpiece_vocab.json`, exactly like `WordPieceTokenizer.encode_word`, and
contractions are applied longest first.

For each command it runs the same stages as Python (section 2), feeds the
previous output back in as `previous_state`, and sets the new pose as the
target of the dog's springs (section 3.4), the nine parameter bars and the
emotion badge. The badge is a simple rule-based label
(`guessEmotion`) computed from the output parameters; it is not a model output.

## 7. Design decisions

| Decision | Reason |
| --- | --- |
| Train from scratch, no pretrained weights | The domain (9 sliders, ~230 words) is tiny; a 179K-parameter model is enough and loads in a fraction of a second. |
| Hybrid tokenizer | A fixed word vocabulary is fast and exact for known words; WordPiece covers inflections and typos without a huge vocabulary. |
| State token | Makes the model conditional on the current pose, so relative and partial commands work. |
| Tanh output plus rescale | The network can never emit a value outside a parameter's valid range. |
| Learned positions | Sequences are at most 32 tokens, so a learned table is simple and sufficient. |
| Client-side inference | No server round-trip per command; the server only hands out files. |
| Synthetic data | Labels are exact by construction, and the generator is cheap to extend. |

## 8. Known limitations

These are deliberate notes on the current behaviour, not promises about fixes.

1. **Padding is included in the mean pool.** Attention ignores padded
   positions, but `RegressionHead` averages all 33 positions, so the amount of
   padding slightly shifts the pooled vector. The model was trained this way,
   so behaviour is consistent; a masked mean would be a cleaner design but
   requires retraining.
2. **`server.py` loads PyTorch at start-up.** The browser demo only needs static
   files, but the server imports PyTorch and loads `checkpoints/best_model.pt`
   for its optional `/predict` endpoint, so both `checkpoints/` and
   `hf_export/` must exist locally.
3. **Single shared state on the server.** `/predict` and `/reset` keep one
   global pose for all clients. The browser demo does not use them.
4. **Out-of-vocabulary input.** Words that cannot be segmented become `[UNK]`
   and carry no meaning for the model.
5. **Test coverage.** The model, preprocessor, tokenizer, vocabulary and the
   browser's text pipeline are covered by tests; the trainer, the WordPiece
   training routine and the rendering/animation code are not. The CI pipeline
   job exercises the trainer, the exporter and the server end-to-end.
