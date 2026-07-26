"""
Dog Emotion inference server.

Loads the trained DogEmotionModel and serves:
    GET  /              → static/index.html
    POST /predict       → run inference, return 9 params
    POST /reset         → reset dog state to neutral

Run:
    venv/bin/pip install flask
    venv/bin/python server.py
Then open http://localhost:5000
"""

import os
import torch
from flask import Flask, request, jsonify, send_from_directory, abort

from model.dog_model import DogEmotionModel
from tokenizer.word_tokenizer import WordTokenizer
from tokenizer.wordpiece_tokenizer import WordPieceTokenizer
from tokenizer.hybrid_tokenizer import HybridTokenizer
from preprocessor.preprocessor import TextPreprocessor
from training.config import CONFIG

# ---------------------------------------------------------------------------
# Load pipeline once at startup
# ---------------------------------------------------------------------------

MAX_SEQ_LEN = CONFIG["max_seq_len"]

print("Loading tokenizer...")
wt = WordTokenizer()
wp = WordPieceTokenizer()
wp.load()
tokenizer = HybridTokenizer(wt, wp, max_seq_len=MAX_SEQ_LEN)

print("Loading preprocessor...")
preprocessor = TextPreprocessor()

print("Loading model...")
model = DogEmotionModel.load("checkpoints/best_model.pt")
model.eval()
print("Ready.\n")

# ---------------------------------------------------------------------------
# State: previous dog params, maintained across requests
# Order: mouth, eyebrow, eyelid, pupil, ear, tail, tongue, blush, tilt
# ---------------------------------------------------------------------------

NEUTRAL = [0.0, 0.0, 0.5, 0.5, 0.0, 0.3, 0.0, 0.0, 0.0]
_state = NEUTRAL[:]

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__, static_folder="static")


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/hf_export/<path:filename>")
def serve_hf_export(filename):
    return send_from_directory("hf_export", filename)


@app.route("/predict", methods=["POST"])
def predict():
    global _state

    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "empty input"}), 400

    # Preprocess + tokenize
    words = preprocessor.preprocess(text)
    clean = " ".join(words) if words else "neutral"
    encoded = tokenizer.encode(clean)

    input_ids      = torch.tensor([encoded["input_ids"]],      dtype=torch.long)
    attention_mask = torch.tensor([encoded["attention_mask"]], dtype=torch.long)
    prev_state     = torch.tensor([_state],                    dtype=torch.float32)

    # Inference
    params = model.predict(input_ids, attention_mask, prev_state)

    # Update state for next request
    _state = list(params.values())

    return jsonify({"params": params, "processed": clean})


@app.route("/reset", methods=["POST"])
def reset():
    global _state
    _state = NEUTRAL[:]
    neutral_params = {
        "mouth":   0.0, "eyebrow": 0.0, "eyelid": 0.5,
        "pupil":   0.5, "ear":     0.0, "tail":   0.3,
        "tongue":  0.0, "blush":   0.0, "tilt":   0.0,
    }
    return jsonify({"params": neutral_params, "processed": "neutral"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
