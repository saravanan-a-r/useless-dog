"""
The browser re-implements the text pipeline in JavaScript (static/index.html).
The model was trained on the Python pipeline, so both must produce identical
token IDs. These tests run the real browser code in Node and compare.

Skipped automatically when Node.js is not installed.
"""

import json
import random
import re
import shutil
import string
import subprocess
from pathlib import Path

import pytest

from preprocessor.preprocessor import TextPreprocessor
from tokenizer.hybrid_tokenizer import HybridTokenizer
from tokenizer.word_tokenizer import WordTokenizer
from tokenizer.wordpiece_tokenizer import WordPieceTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_DIR = ROOT / "tokenizer"
PREPROCESSOR_DIR = ROOT / "preprocessor"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="Node.js is required for the browser parity tests"
)

HARNESS = """
const fs = require('fs');
const MAX_SEQ_LEN = 32;
const read = p => JSON.parse(fs.readFileSync(p, 'utf8'));
%(block)s
setTextAssets({
  vocab:        read(process.argv[2]),
  wordLevel:    read(process.argv[3]),
  wordpiece:    read(process.argv[4]),
  contractions: read(process.argv[5]),
  synonyms:     read(process.argv[6]),
});
const texts = read(process.argv[7]);
const out = texts.map(t => {
  const words = preprocess(t);
  const { ids, mask } = buildSequence(words.length ? words : ['neutral']);
  return { clean: words.join(' ') || 'neutral', ids, mask };
});
fs.writeFileSync(process.argv[8], JSON.stringify(out));
"""

FIXED_CASES = [
    "make the dog happy",
    "Don't make the doggo FURIOUS please!",
    "the dog can't find its ball",          # "can't" -> "cannot" (longest contraction first)
    "I cannot believe it's not happy",
    "he is wagging his tail",
    "perked ears",                          # unknown word, split into WordPiece pieces
    "very happier and sleepily calmly excitedly",
    "zoomies xyzzy qwerty",                 # cannot be segmented -> [UNK]
    "constructor __proto__ toString hasOwnProperty",   # must not hit Object.prototype
    "",
    "!!! ??? ...",
    "a " * 60,                              # longer than the sequence limit
    "happy " * 40,
    "ALL CAPS SHOUTING ABOUT A SAD DOG!!!",
    "it's the dog's tail, isn't it?",
    "'quoted' words 'here' o'clock rock'n'roll",
    "x" * 120,
]


def _text_pipeline_js() -> str:
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    match = re.search(r"// <text-pipeline>(.*?)// </text-pipeline>", html, re.S)
    assert match, "text-pipeline markers are missing from static/index.html"
    return match.group(1)


def _build_corpus() -> list[str]:
    rng = random.Random(20260727)
    vocab_words = [w for w in json.loads((TOKENIZER_DIR / "word_level.json").read_text()) if not w.startswith("[")]
    corpus_words = (TOKENIZER_DIR / "wordpiece_corpus.txt").read_text().split()
    contraction_keys = list(json.loads((PREPROCESSOR_DIR / "contractions.json").read_text()))
    synonym_keys = [
        k for group in json.loads((PREPROCESSOR_DIR / "synonym_map.json").read_text()).values() for k in group
    ]
    noise = ["!", "?", ",", ".", "...", "'", "-", ";", ":", "(", ")"]

    def random_word() -> str:
        return "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(2, 14)))

    pool = vocab_words + corpus_words + synonym_keys
    sentences = list(FIXED_CASES)
    sentences += [f"please {c} look sad" for c in contraction_keys]
    sentences += [f"{c.upper()} the dog" for c in contraction_keys]

    for _ in range(2500):                       # known words, inflections and synonyms
        sentences.append(" ".join(rng.choice(pool) for _ in range(rng.randint(1, 10))))
    for _ in range(800):                        # unknown words mixed with known ones
        parts = [rng.choice(pool) if rng.random() < 0.6 else random_word() for _ in range(rng.randint(1, 8))]
        sentences.append(" ".join(parts))
    for _ in range(500):                        # punctuation, case and contractions
        parts = []
        for _ in range(rng.randint(1, 8)):
            word = rng.choice(pool + contraction_keys)
            if rng.random() < 0.3:
                word = word.upper() if rng.random() < 0.5 else word.capitalize()
            parts.append(word + rng.choice(["", "", rng.choice(noise)]))
        sentences.append(" ".join(parts))
    for _ in range(100):                        # beyond the 29-token limit
        sentences.append(" ".join(rng.choice(pool) for _ in range(rng.randint(30, 60))))
    return sentences


def _python_reference(texts: list[str]) -> list[dict]:
    preprocessor = TextPreprocessor()
    wordpiece = WordPieceTokenizer()
    wordpiece.load()
    tokenizer = HybridTokenizer(WordTokenizer(), wordpiece, max_seq_len=32)
    results = []
    for text in texts:
        words = preprocessor.preprocess(text)
        clean = " ".join(words) if words else "neutral"
        encoded = tokenizer.encode(clean)
        results.append({"clean": clean, "ids": encoded["input_ids"], "mask": encoded["attention_mask"]})
    return results


def _browser_result(texts: list[str], workdir: Path) -> list[dict]:
    script = workdir / "harness.js"
    script.write_text(HARNESS % {"block": _text_pipeline_js()}, encoding="utf-8")
    texts_file = workdir / "texts.json"
    texts_file.write_text(json.dumps(texts), encoding="utf-8")
    out_file = workdir / "out.json"
    subprocess.run(
        [
            "node", str(script),
            str(TOKENIZER_DIR / "vocab.json"),
            str(TOKENIZER_DIR / "word_level.json"),
            str(TOKENIZER_DIR / "wordpiece_vocab.json"),
            str(PREPROCESSOR_DIR / "contractions.json"),
            str(PREPROCESSOR_DIR / "synonym_map.json"),
            str(texts_file), str(out_file),
        ],
        check=True, capture_output=True, text=True, timeout=120,
    )
    return json.loads(out_file.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def parity(tmp_path_factory):
    texts = _build_corpus()
    return texts, _python_reference(texts), _browser_result(texts, tmp_path_factory.mktemp("js_parity"))


def _mismatches(texts, python, browser, key):
    return [(t, p[key], b[key]) for t, p, b in zip(texts, python, browser) if p[key] != b[key]]


def test_corpus_is_large_and_varied(parity):
    texts, python, browser = parity
    assert len(texts) > 3000
    assert len(python) == len(browser) == len(texts)


def test_preprocessing_matches_python(parity):
    texts, python, browser = parity
    bad = _mismatches(texts, python, browser, "clean")
    assert not bad, f"{len(bad)} sentences preprocess differently, e.g. {bad[:3]}"


def test_token_ids_match_python(parity):
    texts, python, browser = parity
    bad = _mismatches(texts, python, browser, "ids")
    assert not bad, f"{len(bad)} sentences tokenize differently, e.g. {[(t, p[:12], b[:12]) for t, p, b in bad[:3]]}"


def test_attention_masks_match_python(parity):
    texts, python, browser = parity
    bad = _mismatches(texts, python, browser, "mask")
    assert not bad, f"{len(bad)} sentences have different attention masks"


@pytest.mark.parametrize(
    "text, expected_clean",
    [
        ("the dog can't find its ball", "dog cannot find ball"),
        ("I can't believe it's not happy", "cannot believe not happy"),
        ("constructor", "constructor"),
    ],
)
def test_known_cases_in_browser(text, expected_clean, tmp_path):
    """Regression cases, checked against the browser code itself.

    "can't" used to become "not" (contractions were not applied longest first) and
    words such as "constructor" could be looked up on Object.prototype.
    """
    assert _python_reference([text])[0]["clean"] == expected_clean
    assert _browser_result([text], tmp_path)[0]["clean"] == expected_clean
