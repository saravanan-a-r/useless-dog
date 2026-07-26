"""
export_to_hf.py — Export DogEmotionModel to ONNX and package for HuggingFace Hub.

Output layout (hf_export/):
    README.md                   HuggingFace model card
    config.json                 Model architecture + parameter metadata
    model.onnx                  ONNX model (opset 17)
    tokenizer/
        vocab.json              Unified vocab  (1155 tokens)
        word_level.json         Word-level vocab
        wordpiece_vocab.json    WordPiece vocab
        tokenizer_config.json   Tokenizer settings (max_seq_len, special tokens)
    preprocessor/
        contractions.json       Contraction expansion map
        synonym_map.json        Synonym normalization map

Usage:
    python export_to_hf.py
    python export_to_hf.py --out my_folder --verify
"""

import argparse
import json
import os
import shutil
import sys


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _copy(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  copied  {src}  →  {dst}")


def _write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  wrote   {path}")


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------

def export_onnx(model, out_path: str, max_seq_len: int) -> None:
    import torch
    import onnx

    model.eval()
    dummy_ids   = torch.zeros(1, max_seq_len, dtype=torch.long)
    dummy_mask  = torch.ones(1, max_seq_len,  dtype=torch.long)
    dummy_state = torch.zeros(1, 9,           dtype=torch.float32)

    out_dir = os.path.dirname(out_path) if os.path.dirname(out_path) else "."
    os.makedirs(out_dir, exist_ok=True)

    # Export to a temp path first — dynamo exporter may produce external .data file
    tmp_path = out_path + ".tmp.onnx"
    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask, dummy_state),
        tmp_path,
        input_names  = ["input_ids", "attention_mask", "previous_state"],
        output_names = ["params"],
        dynamic_axes = {
            "input_ids":      {0: "batch"},
            "attention_mask": {0: "batch"},
            "previous_state": {0: "batch"},
            "params":         {0: "batch"},
        },
        opset_version = 18,
    )

    # Load and re-save as a single self-contained file (no external .data)
    # load_external_data=True pulls weights from any .data sidecar into memory
    proto = onnx.load(tmp_path, load_external_data=True)
    onnx.save_model(
        proto,
        out_path,
        save_as_external_data=False,   # embed everything in one file
    )

    # Clean up temp files
    for f in [tmp_path, tmp_path + ".data", out_path + ".data"]:
        if os.path.exists(f):
            os.remove(f)

    size_mb = os.path.getsize(out_path) / 1024 / 1024
    print(f"  ONNX    {out_path}  ({size_mb:.2f} MB, single-file)")


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_onnx(onnx_path: str, max_seq_len: int) -> None:
    try:
        import onnxruntime as ort
        import numpy as np
    except ImportError:
        print("  [skip] onnxruntime not installed — skipping verification")
        return

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    out = sess.run(["params"], {
        "input_ids":      np.zeros((1, max_seq_len), dtype=np.int64),
        "attention_mask": np.ones((1, max_seq_len),  dtype=np.int64),
        "previous_state": np.zeros((1, 9),           dtype=np.float32),
    })
    params = out[0][0]
    names  = ["mouth","eyebrow","eyelid","pupil","ear","tail","tongue","blush","tilt"]
    print("  verification passed — sample output (neutral input):")
    for name, val in zip(names, params):
        print(f"    {name:>10}: {val:.4f}")


# ---------------------------------------------------------------------------
# Model card
# ---------------------------------------------------------------------------

README_TEMPLATE = """\
---
language: en
tags:
  - onnx
  - dog-emotion
  - animation
  - transformer
  - regression
license: mit
---

# Dog Emotion Model

A lightweight 3-layer transformer trained from scratch (no pretrained weights) that maps
natural-language commands to 9 continuous parameters controlling an animated German
Shepherd SVG.

## Model Details

| Property | Value |
|----------|-------|
| Architecture | 3-layer Transformer encoder |
| Parameters | ~{param_count} |
| Embedding dim | 64 |
| Attention heads | 4 |
| FF dim | 128 |
| Vocab size | 1,155 tokens |
| Max sequence length | 32 |
| Training samples | 20,000 (synthetic) |
| Output | 9 float parameters |

## Output Parameters

| # | Name | Range | Meaning |
|---|------|-------|---------|
| 0 | mouth | [-1, 1] | -1 = frown, 1 = smile |
| 1 | eyebrow | [-1, 1] | -1 = angry/furrowed, 1 = raised/worried |
| 2 | eyelid | [0, 1] | 0 = open, 1 = closed |
| 3 | pupil | [0, 1] | 0 = constricted, 1 = dilated |
| 4 | ear | [-1, 1] | -1 = perked/alert, 1 = droopy/sad |
| 5 | tail | [0, 1] | 0 = still, 1 = wagging fast |
| 6 | tongue | [0, 1] | 0 = hidden, 1 = fully out |
| 7 | blush | [0, 1] | 0 = none, 1 = visible |
| 8 | tilt | [-1, 1] | -1 = tilt left, 1 = tilt right |

## Usage (ONNX / onnxruntime)

```python
import json, re, onnxruntime as ort, numpy as np

# -- Load vocab and tokenizer config --
with open("tokenizer/vocab.json")           as f: vocab = json.load(f)
with open("tokenizer/tokenizer_config.json") as f: tok_cfg = json.load(f)
with open("preprocessor/synonym_map.json")  as f:
    raw = json.load(f)
    synonym_map = {}
    for cat in raw.values():
        synonym_map.update(cat)
with open("preprocessor/contractions.json") as f: contractions = json.load(f)

MAX_SEQ_LEN = tok_cfg["max_seq_len"]
PAD   = vocab["[PAD]"]
START = vocab["[START]"]
END   = vocab["[END]"]
SEP   = vocab["[SEP]"]
UNK   = vocab["[UNK]"]

def preprocess(text):
    text = text.lower()
    for c, e in contractions.items():
        text = text.replace(c, e)
    text = re.sub(r"[^a-z0-9\\s]", " ", text)
    words = text.split()
    words = [synonym_map.get(w, w) for w in words]
    stop = {"the","a","an","please","can","you","i","want","to","my","your","is",
            "are","was","be","have","has","do","will","would","of","in","on","at",
            "for","with","by","as","it","he","she","they","we"}
    keep = {"not","more","less","very","slightly","now","also","but","and","too","no","never","stop"}
    return [w for w in words if w in keep or w not in stop]

def encode(text):
    words   = preprocess(text)
    ids     = [vocab.get(w, UNK) for w in words]
    content = ids[: MAX_SEQ_LEN - 3]
    seq     = [START] + content + [SEP, END]
    pad_len = MAX_SEQ_LEN - len(seq)
    input_ids      = seq + [PAD] * pad_len
    attention_mask = [1] * len(seq) + [0] * pad_len
    return input_ids, attention_mask

# -- Run inference --
sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
NEUTRAL = [0.0, 0.0, 0.5, 0.5, 0.0, 0.3, 0.0, 0.0, 0.0]
previous_state = NEUTRAL[:]

def predict(text):
    global previous_state
    ids, mask = encode(text)
    out = sess.run(["params"], {
        "input_ids":      np.array([ids],  dtype=np.int64),
        "attention_mask": np.array([mask], dtype=np.int64),
        "previous_state": np.array([previous_state], dtype=np.float32),
    })
    params = out[0][0].tolist()
    previous_state = params
    names = ["mouth","eyebrow","eyelid","pupil","ear","tail","tongue","blush","tilt"]
    return dict(zip(names, params))

print(predict("make the dog happy and excited"))
```
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Export DogEmotionModel to HuggingFace format")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt",
                        help="Path to .pt checkpoint (default: checkpoints/best_model.pt)")
    parser.add_argument("--out", default="hf_export",
                        help="Output folder (default: hf_export)")
    parser.add_argument("--verify", action="store_true",
                        help="Run ONNX inference verification after export")
    args = parser.parse_args()

    out = args.out
    print(f"\n{'='*60}")
    print(f"  DogEmotionModel → HuggingFace export")
    print(f"  checkpoint : {args.checkpoint}")
    print(f"  output     : {out}/")
    print(f"{'='*60}\n")

    # ── 1. Load model ──────────────────────────────────────────────────
    print("[1/5] Loading model...")
    from model.dog_model import DogEmotionModel
    model = DogEmotionModel.load(args.checkpoint)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  loaded — {total_params:,} parameters\n")

    max_seq_len = model.config["max_seq_len"]

    # ── 2. Export ONNX ─────────────────────────────────────────────────
    print("[2/5] Exporting ONNX model...")
    onnx_path = os.path.join(out, "model.onnx")
    export_onnx(model, onnx_path, max_seq_len)
    print()

    # ── 3. Write config.json ───────────────────────────────────────────
    print("[3/5] Writing config.json...")
    config = {
        **model.config,
        "model_type": "dog_emotion_transformer",
        "onnx_opset": 18,
        "param_names":    ["mouth","eyebrow","eyelid","pupil","ear","tail","tongue","blush","tilt"],
        "param_ranges":   {
            "mouth":   [-1, 1],  "eyebrow": [-1, 1],
            "eyelid":  [0,  1],  "pupil":   [0,  1],
            "ear":     [-1, 1],  "tail":    [0,  1],
            "tongue":  [0,  1],  "blush":   [0,  1],
            "tilt":    [-1, 1],
        },
        "neutral_state":  [0.0, 0.0, 0.5, 0.5, 0.0, 0.3, 0.0, 0.0, 0.0],
        "total_parameters": total_params,
    }
    _write_json(os.path.join(out, "config.json"), config)
    print()

    # ── 4. Copy tokenizer + preprocessor files ─────────────────────────
    print("[4/5] Copying tokenizer and preprocessor files...")

    base = os.path.dirname(__file__)
    tok_src  = os.path.join(base, "tokenizer")
    pre_src  = os.path.join(base, "preprocessor")
    tok_dst  = os.path.join(out, "tokenizer")
    pre_dst  = os.path.join(out, "preprocessor")

    _copy(os.path.join(tok_src, "vocab.json"),          os.path.join(tok_dst, "vocab.json"))
    _copy(os.path.join(tok_src, "word_level.json"),     os.path.join(tok_dst, "word_level.json"))
    _copy(os.path.join(tok_src, "wordpiece_vocab.json"),os.path.join(tok_dst, "wordpiece_vocab.json"))
    _copy(os.path.join(pre_src, "contractions.json"),   os.path.join(pre_dst, "contractions.json"))
    _copy(os.path.join(pre_src, "synonym_map.json"),    os.path.join(pre_dst, "synonym_map.json"))

    # tokenizer_config.json — settings needed to reconstruct encoding
    _write_json(os.path.join(tok_dst, "tokenizer_config.json"), {
        "tokenizer_type": "hybrid",
        "max_seq_len": max_seq_len,
        "vocab_size": model.config["vocab_size"],
        "special_tokens": {
            "[PAD]":   0,
            "[UNK]":   1,
            "[START]": 2,
            "[END]":   3,
            "[SEP]":   4,
        },
        "sequence_format": "[START] <tokens> [SEP] [END] [PAD]...",
        "wp_offset": "word_vocab_size",
        "note": "Word-level lookup first; WordPiece fallback for unknowns. IDs offset by word vocab size.",
    })
    print()

    # ── 5. Write README (model card) ───────────────────────────────────
    print("[5/5] Writing README.md (model card)...")
    readme_path = os.path.join(out, "README.md")
    os.makedirs(out, exist_ok=True)
    with open(readme_path, "w") as f:
        f.write(README_TEMPLATE.replace("{param_count}", f"{total_params:,}"))
    print(f"  wrote   {readme_path}")
    print()

    # ── Optional: verify ───────────────────────────────────────────────
    if args.verify:
        print("[verify] Running ONNX inference check...")
        verify_onnx(onnx_path, max_seq_len)
        print()

    # ── Summary ────────────────────────────────────────────────────────
    print("="*60)
    print(f"  Export complete!  →  {out}/")
    print()
    print("  Files:")
    for root, dirs, files in os.walk(out):
        dirs[:] = sorted(d for d in dirs)
        level   = root.replace(out, "").count(os.sep)
        indent  = "  " + "  " * level
        if root != out:
            print(f"{indent}{os.path.basename(root)}/")
        sub = "  " + "  " * (level + 1)
        for fname in sorted(files):
            fpath = os.path.join(root, fname)
            size  = os.path.getsize(fpath)
            size_str = f"{size/1024:.1f} KB" if size < 1_000_000 else f"{size/1024/1024:.2f} MB"
            print(f"{sub}{fname}  ({size_str})")
    print()
    print("  To push to HuggingFace Hub:")
    print(f"    cd {out}")
    print("    git init && git lfs install")
    print("    git lfs track '*.onnx'")
    print("    huggingface-cli login")
    print("    huggingface-cli repo create dog-emotion-model --type model")
    print("    git remote add origin https://huggingface.co/<your-username>/dog-emotion-model")
    print("    git add . && git commit -m 'Initial export'")
    print("    git push origin main")
    print("="*60)


if __name__ == "__main__":
    main()
