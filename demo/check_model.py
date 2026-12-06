"""Sanity check for the model that ships with the GitHub Pages demo.

Runs demo/model.onnx through ONNX Runtime with the repository's own
preprocessor and tokenizer, and fails if the outputs are out of range or if a
few obvious commands don't move the dog the right way. Only needs numpy and
onnxruntime (no torch).

    python demo/check_model.py
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from preprocessor.preprocessor import TextPreprocessor  # noqa: E402
from tokenizer.hybrid_tokenizer import HybridTokenizer  # noqa: E402
from tokenizer.word_tokenizer import WordTokenizer  # noqa: E402
from tokenizer.wordpiece_tokenizer import WordPieceTokenizer  # noqa: E402

NAMES = ["mouth", "eyebrow", "eyelid", "pupil", "ear", "tail", "tongue", "blush", "tilt"]
NEUTRAL = [0.0, 0.0, 0.5, 0.5, 0.0, 0.3, 0.0, 0.0, 0.0]
BIPOLAR = {"mouth", "eyebrow", "ear", "tilt"}

# (command, parameter, comparison, threshold), each starting from the neutral pose
EXPECTATIONS = [
    ("make the dog happy", "mouth", ">", 0.5),
    ("make the dog happy", "tail", ">", 0.5),
    ("look sad", "mouth", "<", -0.3),
    ("you are very sleepy", "eyelid", ">", 0.7),
    ("stick your tongue out", "tongue", ">", 0.7),
    ("look shy", "blush", ">", 0.4),
]


def main() -> int:
    preprocessor = TextPreprocessor()
    wordpiece = WordPieceTokenizer()
    wordpiece.load()
    tokenizer = HybridTokenizer(WordTokenizer(), wordpiece, max_seq_len=32)
    session = ort.InferenceSession(str(ROOT / "demo" / "model.onnx"))

    def predict(text: str) -> dict:
        words = preprocessor.preprocess(text)
        encoded = tokenizer.encode(" ".join(words) if words else "neutral")
        out = session.run(["params"], {
            "input_ids": np.array([encoded["input_ids"]], dtype=np.int64),
            "attention_mask": np.array([encoded["attention_mask"]], dtype=np.int64),
            "previous_state": np.array([NEUTRAL], dtype=np.float32),
        })[0][0]
        return dict(zip(NAMES, out.tolist()))

    failures = []
    for text, name, op, threshold in EXPECTATIONS:
        params = predict(text)
        for key, value in params.items():
            low = -1.0 if key in BIPOLAR else 0.0
            if not (np.isfinite(value) and low - 1e-6 <= value <= 1.0 + 1e-6):
                failures.append(f"{text!r}: {key}={value} is out of range")
        value = params[name]
        ok = value > threshold if op == ">" else value < threshold
        print(f"{'ok  ' if ok else 'FAIL'} {text!r:26} {name} = {value:+.3f} (want {op} {threshold})")
        if not ok:
            failures.append(f"{text!r}: {name}={value:.3f}, expected {op} {threshold}")

    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print("demo model looks fine")
    return 0


if __name__ == "__main__":
    sys.exit(main())
