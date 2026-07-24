"""
Dataset Generator for Dog SVG Emotion Controller
Generates 20,000 synthetic (input_text, previous_state, target_params) triples
across 15 categories. Pure Python + json + random + uuid. No ML libraries.

Run: cd /Users/saravananar/git/dog && venv/bin/python -m data.dataset_generator
"""

import json
import os
import random
import uuid
from collections import defaultdict, Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PARAM_NAMES = ["mouth", "eyebrow", "eyelid", "pupil", "ear", "tail", "tongue", "blush", "tilt"]
PARAM_RANGES = [(-1, 1), (-1, 1), (0, 1), (0, 1), (-1, 1), (0, 1), (0, 1), (0, 1), (-1, 1)]

PRESETS = {
    "happy":     [0.8,  0.2,  0.15, 0.6,  0.2,  0.9,  0.9,  0.5,  0.15],
    "angry":     [-0.9, -0.85, 0.25, 0.3, -0.5,  0.0,  0.0,  0.0, -0.1],
    "sad":       [-0.7,  0.7,  0.35, 0.7,  0.8,  0.0,  0.0,  0.0, -0.2],
    "excited":   [1.0,   0.4,  0.0,  0.9, -0.3,  1.0,  1.0,  0.3,  0.25],
    "sleepy":    [0.1,   0.3,  0.85, 0.3,  0.6,  0.05, 0.0,  0.0, -0.15],
    "surprised": [0.2,   0.6,  0.0,  1.0, -0.7,  0.5,  0.0,  0.2,  0.3],
    "neutral":   [0.15,  0.0,  0.0,  0.5,  0.0,  0.2,  0.0,  0.0,  0.0],
    "scared":    [-0.3,  0.8,  0.1,  0.9,  0.9,  0.0,  0.0,  0.0, -0.3],
    "confused":  [0.0,   0.5,  0.1,  0.7,  0.3,  0.1,  0.0,  0.0,  0.5],
    "loving":    [0.6,   0.2,  0.3,  0.8,  0.2,  0.7,  0.3,  0.8,  0.1],
    "playful":   [0.9,   0.3,  0.0,  0.7, -0.4,  1.0,  0.8,  0.2,  0.35],
    "disgusted": [-0.5, -0.4,  0.3,  0.2, -0.2,  0.0,  0.4,  0.0, -0.15],
}

EXTENDED_PRESETS = {
    "calm":        [0.2,   0.0,  0.1,  0.45, 0.0,  0.1,  0.0,  0.0,  0.0],
    "shy":         [0.2,   0.3,  0.2,  0.5,  0.3,  0.1,  0.0,  0.6, -0.25],
    "anxious":     [-0.1,  0.6,  0.15, 0.75, 0.5,  0.0,  0.0,  0.0, -0.2],
    "bored":       [0.0,   0.1,  0.4,  0.35, 0.2,  0.05, 0.0,  0.0,  0.0],
    "proud":       [0.5,  -0.1,  0.05, 0.55, -0.3, 0.4,  0.0,  0.0,  0.1],
    "guilty":      [-0.4,  0.5,  0.25, 0.6,  0.7,  0.0,  0.0,  0.1, -0.35],
    "embarrassed": [0.1,   0.4,  0.2,  0.5,  0.4,  0.1,  0.0,  0.8, -0.1],
}

INTENSITY_SCALE = {
    "very": 1.3, "extremely": 1.6, "super": 1.4, "slightly": 0.4,
    "barely": 0.2, "a little": 0.35, "somewhat": 0.5, "moderately": 0.6,
    "partially": 0.55, "fully": 1.0, "completely": 1.0, "deeply": 1.2,
    "heavily": 1.2, "gently": 0.3, "halfway": 0.5, "almost": 0.85, "nearly": 0.8,
}

EMOTION_SYNONYMS = {
    "happy":     ["happy", "joyful", "cheerful", "gleeful", "delighted",
                  "pleased", "content", "blissful", "overjoyed"],
    "angry":     ["angry", "furious", "mad", "irritated", "livid",
                  "enraged", "irate", "agitated", "cross", "grumpy"],
    "sad":       ["sad", "melancholy", "gloomy", "miserable", "unhappy",
                  "depressed", "sorrowful", "dejected", "forlorn", "glum",
                  "downcast", "woeful", "sombre", "sulky", "wistful"],
    "excited":   ["excited", "thrilled", "pumped", "hyper", "ecstatic",
                  "elated", "stoked"],
    "sleepy":    ["sleepy", "drowsy", "tired", "exhausted", "weary",
                  "sluggish", "lethargic", "fatigued", "dazed"],
    "surprised": ["surprised", "shocked", "startled", "astonished", "amazed",
                  "astounded", "stunned"],
    "scared":    ["scared", "frightened", "terrified", "fearful", "petrified",
                  "afraid", "horrified"],
    "confused":  ["confused", "puzzled", "baffled", "bewildered", "perplexed",
                  "dumbfounded", "dopey", "woozy"],
    "loving":    ["loving", "affectionate", "adoring", "tender", "fond"],
    "playful":   ["playful", "peppy", "perky", "lively", "mischievous"],
    "disgusted": ["disgusted", "revolted", "appalled"],
    "neutral":   ["neutral", "normal", "default"],
    "calm":      ["calm", "serene", "tranquil", "mellow", "peaceful", "composed"],
    "shy":       ["shy", "sheepish", "timid", "bashful"],
    "anxious":   ["anxious", "nervous", "uneasy", "restless", "worried", "flustered"],
    "bored":     ["bored"],
    "proud":     ["proud"],
    "guilty":    ["guilty"],
    "embarrassed": ["embarrassed"],
}

# Synonym → canonical  (from synonym_map.json)
SYNONYM_EMOTIONS = {
    "cheerful": "happy", "gleaming": "happy", "joyous": "happy",
    "elated": "excited", "overjoyed": "happy", "delighted": "happy",
    "pleased": "happy", "content": "happy", "blissful": "happy",
    "ecstatic": "excited", "thrilled": "excited", "pumped": "excited",
    "hyper": "excited", "stoked": "excited", "furious": "angry",
    "mad": "angry", "irritated": "angry", "livid": "angry",
    "enraged": "angry", "irate": "angry", "agitated": "angry",
    "cross": "angry", "grumpy": "angry", "melancholy": "sad",
    "gloomy": "sad", "unhappy": "sad", "miserable": "sad",
    "depressed": "sad", "sorrowful": "sad", "dejected": "sad",
    "forlorn": "sad", "glum": "sad", "downcast": "sad",
    "woeful": "sad", "drowsy": "sleepy", "tired": "sleepy",
    "exhausted": "sleepy", "weary": "sleepy", "sluggish": "sleepy",
    "lethargic": "sleepy", "fatigued": "sleepy", "dazed": "sleepy",
    "shocked": "surprised", "startled": "surprised", "astonished": "surprised",
    "astounded": "surprised", "stunned": "surprised", "amazed": "surprised",
    "bewildered": "confused", "baffled": "confused", "puzzled": "confused",
    "perplexed": "confused", "dumbfounded": "confused",
    "frightened": "scared", "afraid": "scared", "terrified": "scared",
    "horrified": "scared", "petrified": "scared", "fearful": "scared",
    "nervous": "anxious", "uneasy": "anxious", "restless": "anxious",
    "worried": "anxious", "flustered": "anxious",
    "affectionate": "loving", "adoring": "loving", "tender": "loving",
    "fond": "loving", "peppy": "playful", "perky": "playful",
    "lively": "playful", "mischievous": "playful",
    "serene": "calm", "tranquil": "calm", "mellow": "calm",
    "peaceful": "calm", "composed": "calm",
    "sheepish": "shy", "timid": "shy", "bashful": "shy",
    "sombre": "sad", "somber": "sad", "sulky": "sad", "wistful": "sad",
}

# Dog subject synonyms from synonym_map.json
SUBJECT_SYNONYMS = ["dog", "pup", "puppy", "doggo", "pupper", "doggy", "pooch", "canine", "hound", "pet"]

# Verb → (param_index, canonical_value)
VERB_TO_PARAM = {
    "wag":              (5, 0.85),
    "smile":            (0, 0.8),
    "frown":            (0, -0.8),
    "pant":             (6, 0.85),
    "blush":            (7, 0.7),
    "squint":           (2, 0.6),
    "raise eyebrows":   (1, 0.7),
    "furrow brows":     (1, -0.7),
    "droop ears":       (4, 0.8),
    "perk ears":        (4, -0.5),
    "dilate pupils":    (3, 0.85),
    "constrict pupils": (3, 0.2),
    "open eyes":        (2, 0.0),
    "close eyes":       (2, 0.9),
    "widen eyes":       (2, 0.05),
    "open mouth":       (0, 0.7),
    "close mouth":      (0, 0.0),
    "stick out tongue": (6, 0.9),
    "tilt left":        (8, -0.5),
    "tilt right":       (8, 0.5),
}

DESCRIPTOR_TO_VALUE = {
    ("mouth",   "big smile"):        0.95,
    ("mouth",   "slight frown"):    -0.35,
    ("mouth",   "big frown"):       -0.9,
    ("eyelid",  "half-closed"):      0.5,
    ("eyelid",  "barely open"):      0.8,
    ("eyelid",  "fully closed"):     0.95,
    ("eyelid",  "wide open"):        0.0,
    ("tail",    "fully wagging"):    1.0,
    ("tail",    "completely still"): 0.0,
    ("tongue",  "all the way out"):  1.0,
    ("tongue",  "no tongue"):        0.0,
    ("blush",   "no blush"):         0.0,
    ("blush",   "barely visible"):   0.15,
    ("blush",   "full blush"):       0.9,
    ("pupil",   "tiny"):             0.1,
    ("pupil",   "huge"):             0.95,
    ("ear",     "fully droopy"):     1.0,
    ("ear",     "fully perked"):    -1.0,
    ("eyebrow", "fully raised"):     0.9,
    ("eyebrow", "fully furrowed"):  -0.9,
}

DELTA_MAP = {
    "more":          +0.2,
    "less":          -0.2,
    "a bit more":    +0.1,
    "a lot more":    +0.35,
    "much less":     -0.35,
    "slightly more": +0.08,
    "faster":        +0.25,
    "slower":        -0.25,
    "higher":        +0.2,
    "lower":         -0.2,
    "increase":      +0.2,
    "decrease":      -0.2,
}

NEGATE_MAP = {
    "stop wagging":    (5, 0.0),
    "no tongue":       (6, 0.0),
    "no blush":        (7, 0.0),
    "don't tilt":      (8, 0.0),
    "relax eyebrows":  (1, 0.0),
    "stop frowning":   (0, 0.15),
    "open eyes":       (2, 0.0),
    "flatten ears":    (4, 0.0),
    "close mouth":     (0, 0.0),
    "hide tongue":     (6, 0.0),
    "stop blush":      (7, 0.0),
    "stop tail":       (5, 0.0),
    "straighten head": (8, 0.0),
}

TILT_VALUES = {
    "tilt left":           -0.5,
    "tilt right":           0.5,
    "tilt slightly left":  -0.2,
    "tilt slightly right":  0.2,
    "head tilt":            0.45,
    "no tilt":              0.0,
    "straighten":           0.0,
    "lean left":           -0.4,
    "lean right":           0.4,
}

SCENARIO_MAP = {
    "treat":        "excited",
    "door":         "excited",
    "squirrel":     "excited",
    "nap time":     "sleepy",
    "thunder":      "scared",
    "lost toy":     "sad",
    "belly rubs":   "happy",
    "vet":          "scared",
    "fetch":        "playful",
    "waiting food": "excited",
    "woke up":      "sleepy",
    "new dog":      "confused",
    "owner home":   "excited",
    "bath time":    "scared",
    "walk":         "excited",
    "stranger":     "confused",
    "cuddle":       "loving",
    "scolded":      "guilty",
}

CATEGORY_COUNTS = {
    "pure_preset":       2800,
    "intensity_preset":  2400,
    "extended_emotion":  1000,
    "single_feature":    1800,
    "feature_intensity": 1400,
    "direct_value":      1000,
    "relative_delta":    1800,
    "negation":          1200,
    "multi_feature":     1400,
    "blend_emotion":     1400,
    "narrative":         1000,
    "reset":              600,
    "hold_partial":       800,
    "tilt_only":          600,
    "affectionate":       800,
}

# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def clip_param(value, param_idx):
    lo, hi = PARAM_RANGES[param_idx]
    return round(max(lo, min(hi, value)), 4)


def add_noise(params, scale=0.04):
    return [clip_param(p + random.uniform(-scale, scale), i) for i, p in enumerate(params)]


def sample_previous_state(mode="any"):
    """Sample a previous state with jitter."""
    if mode == "any":
        base = random.choice(list(PRESETS.values()))
    elif mode == "non_neutral":
        base = random.choice([v for k, v in PRESETS.items() if k != "neutral"])
    elif mode == "neutral":
        base = PRESETS["neutral"]
    else:
        base = random.choice(list(PRESETS.values()))
    return [clip_param(b + random.uniform(-0.06, 0.06), i) for i, b in enumerate(base)]


def make_id():
    return str(uuid.uuid4())


def validate_sample(sample):
    """Check hard quality rules R1-R9. Returns True if valid."""
    tp = sample["target_params"]
    ps = sample["previous_state"]

    if len(tp) != 9 or len(ps) != 9:
        return False

    for i, v in enumerate(tp):
        lo, hi = PARAM_RANGES[i]
        if not (lo - 1e-6 <= v <= hi + 1e-6):
            return False
    for i, v in enumerate(ps):
        lo, hi = PARAM_RANGES[i]
        if not (lo - 1e-6 <= v <= hi + 1e-6):
            return False

    if not sample["input_text"].strip():
        return False

    if len(sample["input_text"]) > 120:
        return False

    if sample["category"] not in CATEGORY_COUNTS:
        return False

    return True


def prev_hash(prev):
    return tuple(round(v, 2) for v in prev)


def rand_subject():
    """Return a random dog subject synonym occasionally."""
    if random.random() < 0.3:
        return random.choice(SUBJECT_SYNONYMS[1:])
    return "dog"


def rand_emotion_word(emotion):
    """Return the emotion word or a synonym."""
    syns = EMOTION_SYNONYMS.get(emotion, [emotion])
    return random.choice(syns)


# ---------------------------------------------------------------------------
# Deduplication: track (text, prev_hash) pairs per category
# R9: No duplicate (input_text, previous_state_hash) pairs
# We allow same text with different previous_state (different sample per R9)
# ---------------------------------------------------------------------------

def make_sample_key(text, prev):
    return (text, prev_hash(prev))


# ---------------------------------------------------------------------------
# Category A — Pure Emotion Preset
# ---------------------------------------------------------------------------

TEMPLATES_A = [
    "{emotion}",
    "make the {subject} {emotion}",
    "show me {emotion}",
    "go {emotion}",
    "be {emotion}",
    "{emotion} face",
    "look {emotion}",
    "the {subject} is {emotion}",
    "{subject} should look {emotion}",
    "make it {emotion}",
    "{subject} goes {emotion}",
    "switch to {emotion}",
    "set to {emotion}",
    "{emotion} mode",
    "I want {emotion}",
    "{subject} looks {emotion}",
    "put the {subject} in {emotion} mode",
    "{subject} feeling {emotion}",
    "now {emotion}",
    "{emotion} please",
    "can you be {emotion}",
    "try looking {emotion}",
    "{subject} should be {emotion} now",
    "make {subject} look {emotion}",
    "change to {emotion}",
]


def gen_pure_preset(n, seen_keys):
    samples = []
    emotions = list(PRESETS.keys())
    n_noop = max(1, int(n * 0.05))
    n_regular = n - n_noop
    idx = 0

    # Regular samples
    while len(samples) < n_regular:
        emotion = random.choice(emotions)
        ew = rand_emotion_word(emotion)
        subj = rand_subject()
        template = random.choice(TEMPLATES_A)
        text = template.format(emotion=ew, subject=subj)
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        target = add_noise(PRESETS[emotion])
        samples.append({
            "id": make_id(),
            "category": "pure_preset",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": emotion,
                "template_id": f"A_{(idx % len(TEMPLATES_A)):02d}",
                "intensity": None,
                "edge_case": None,
            },
        })
        idx += 1

    # No-op samples (EC-9)
    for i in range(n_noop):
        emotion = random.choice(emotions)
        ew = rand_emotion_word(emotion)
        subj = rand_subject()
        template = random.choice(TEMPLATES_A)
        text = template.format(emotion=ew, subject=subj)
        prev = add_noise(PRESETS[emotion], scale=0.02)
        key = make_sample_key(text, prev)
        seen_keys.add(key)
        target = [clip_param(p + random.uniform(-0.02, 0.02), i) for i, p in enumerate(prev)]
        samples.append({
            "id": make_id(),
            "category": "pure_preset",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": emotion,
                "template_id": "A_noop",
                "intensity": None,
                "edge_case": "EC-9_noop",
            },
        })

    return samples


# ---------------------------------------------------------------------------
# Category B — Intensity-Scaled Preset
# ---------------------------------------------------------------------------

TEMPLATES_B = [
    "{intensity} {emotion}",
    "make the {subject} {intensity} {emotion}",
    "look {intensity} {emotion}",
    "be {intensity} {emotion}",
    "the {subject} is {intensity} {emotion}",
    "go {intensity} {emotion}",
    "{intensity} {emotion} face",
    "show me {intensity} {emotion}",
    "make it {intensity} {emotion}",
    "only {intensity} {emotion}",
    "just a {intensity} {emotion}",
    "{subject} looks {intensity} {emotion}",
    "{intensity} more {emotion}",
    "make the {subject} look {intensity} {emotion}",
    "{subject} should be {intensity} {emotion}",
    "I want {intensity} {emotion}",
    "{intensity} {emotion} please",
    "a {intensity} {emotion} expression",
    "switch to {intensity} {emotion}",
    "{emotion} but {intensity}",
]


def compute_intensity_preset(emotion, modifier):
    base = PRESETS[emotion]
    scale = INTENSITY_SCALE[modifier]
    neutral = PRESETS["neutral"]
    result = []
    for i, (b, n) in enumerate(zip(base, neutral)):
        lo, hi = PARAM_RANGES[i]
        if scale <= 1.0:
            v = n + scale * (b - n)
        else:
            v = b + (scale - 1.0) * (hi - b)
        result.append(clip_param(v, i))
    return result


def gen_intensity_preset(n, seen_keys):
    samples = []
    emotions = [e for e in PRESETS.keys() if e != "neutral"]
    intensities = list(INTENSITY_SCALE.keys())
    intensity_usage = {k: 0 for k in intensities}
    idx = 0

    while len(samples) < n:
        emotion = random.choice(emotions)
        ew = rand_emotion_word(emotion)
        subj = rand_subject()
        max_allowed = int(n * 0.30)
        valid_intensities = [k for k in intensities if intensity_usage[k] < max_allowed]
        if not valid_intensities:
            valid_intensities = intensities
        modifier = random.choice(valid_intensities)
        template = random.choice(TEMPLATES_B)
        text = template.format(intensity=modifier, emotion=ew, subject=subj)
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        intensity_usage[modifier] += 1

        target = compute_intensity_preset(emotion, modifier)
        samples.append({
            "id": make_id(),
            "category": "intensity_preset",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": emotion,
                "template_id": f"B_{(idx % len(TEMPLATES_B)):02d}",
                "intensity": modifier,
                "edge_case": None,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category C — Extended Emotion
# ---------------------------------------------------------------------------

TEMPLATES_C = [
    "{emotion}",
    "make the {subject} look {emotion}",
    "be {emotion}",
    "{subject} is {emotion}",
    "go {emotion}",
    "{emotion} {subject}",
    "show me {emotion}",
    "the {subject} feels {emotion}",
    "make the {subject} {emotion}",
    "{subject} looks {emotion}",
    "switch to {emotion}",
    "{emotion} face",
    "make it {emotion}",
    "{subject} should be {emotion}",
    "I want {subject} to look {emotion}",
    "{emotion} expression",
    "now {emotion}",
    "{emotion} mode",
    "look {emotion}",
    "change to {emotion}",
]


def gen_extended_emotion(n, seen_keys):
    samples = []
    emotions = list(EXTENDED_PRESETS.keys())
    idx = 0

    while len(samples) < n:
        emotion = random.choice(emotions)
        syns = EMOTION_SYNONYMS.get(emotion, [emotion])
        ew = random.choice(syns)
        subj = rand_subject()
        template = random.choice(TEMPLATES_C)
        text = template.format(emotion=ew, subject=subj)
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        target = add_noise(EXTENDED_PRESETS[emotion])
        samples.append({
            "id": make_id(),
            "category": "extended_emotion",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": emotion,
                "template_id": f"C_{(idx % len(TEMPLATES_C)):02d}",
                "intensity": None,
                "edge_case": None,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category D — Single Feature Imperative
# ---------------------------------------------------------------------------

VERB_INFO = {
    "wag":              {"body_part": "tail",     "verb_ing": "wagging",      "state": "wagging",      "param": 5},
    "smile":            {"body_part": "mouth",    "verb_ing": "smiling",       "state": "smiling",      "param": 0},
    "frown":            {"body_part": "mouth",    "verb_ing": "frowning",      "state": "frowning",     "param": 0},
    "pant":             {"body_part": "tongue",   "verb_ing": "panting",       "state": "panting",      "param": 6},
    "blush":            {"body_part": "cheeks",   "verb_ing": "blushing",      "state": "blushing",     "param": 7},
    "squint":           {"body_part": "eyes",     "verb_ing": "squinting",     "state": "squinting",    "param": 2},
    "raise eyebrows":   {"body_part": "eyebrows", "verb_ing": "raising",       "state": "raised",       "param": 1},
    "furrow brows":     {"body_part": "brows",    "verb_ing": "furrowing",     "state": "furrowed",     "param": 1},
    "droop ears":       {"body_part": "ears",     "verb_ing": "drooping",      "state": "droopy",       "param": 4},
    "perk ears":        {"body_part": "ears",     "verb_ing": "perking",       "state": "perked",       "param": 4},
    "dilate pupils":    {"body_part": "pupils",   "verb_ing": "dilating",      "state": "dilated",      "param": 3},
    "constrict pupils": {"body_part": "pupils",   "verb_ing": "constricting",  "state": "constricted",  "param": 3},
    "open eyes":        {"body_part": "eyes",     "verb_ing": "opening",       "state": "open",         "param": 2},
    "close eyes":       {"body_part": "eyes",     "verb_ing": "closing",       "state": "closed",       "param": 2},
    "widen eyes":       {"body_part": "eyes",     "verb_ing": "widening",      "state": "wide",         "param": 2},
    "open mouth":       {"body_part": "mouth",    "verb_ing": "opening",       "state": "open",         "param": 0},
    "close mouth":      {"body_part": "mouth",    "verb_ing": "closing",       "state": "closed",       "param": 0},
    "stick out tongue": {"body_part": "tongue",   "verb_ing": "sticking out",  "state": "out",          "param": 6},
    "tilt left":        {"body_part": "head",     "verb_ing": "tilting",       "state": "tilted left",  "param": 8},
    "tilt right":       {"body_part": "head",     "verb_ing": "tilting",       "state": "tilted right", "param": 8},
}

TEMPLATES_D = [
    "{verb} the {body_part}",
    "{verb} {body_part}",
    "{body_part} {verb_ing}",
    "make the {body_part} {verb_ing}",
    "{verb} your {body_part}",
    "get the {body_part} to {verb}",
    "have the {body_part} {verb_ing}",
    "let the {body_part} {verb_ing}",
    "start {verb_ing} the {body_part}",
    "put the {body_part} {state}",
    "{body_part} should {verb}",
    "go ahead and {verb} the {body_part}",
    "please {verb} the {body_part}",
    "I want you to {verb} the {body_part}",
    "can you {verb} the {body_part}",
    "make {body_part} {state}",
    "{body_part} needs to {verb}",
    "try {verb_ing} the {body_part}",
    "begin {verb_ing} the {body_part}",
    "now {verb} the {body_part}",
]


def gen_single_feature(n, seen_keys):
    samples = []
    verbs = list(VERB_TO_PARAM.keys())
    part_usage = {}
    idx = 0

    while len(samples) < n:
        verb_key = random.choice(verbs)
        param_idx, canonical_val = VERB_TO_PARAM[verb_key]
        info = VERB_INFO.get(verb_key, {
            "body_part": PARAM_NAMES[param_idx],
            "verb_ing": verb_key + "ing",
            "state": verb_key,
            "param": param_idx,
        })
        body_part = info["body_part"]

        # R11: no single body part > 25% of category
        max_bp = int(n * 0.25)
        if part_usage.get(body_part, 0) >= max_bp:
            continue

        template = random.choice(TEMPLATES_D)
        verb_word = verb_key.split()[0] if " " in verb_key else verb_key
        text = template.format(
            verb=verb_word,
            body_part=body_part,
            verb_ing=info["verb_ing"],
            state=info["state"],
        )
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        part_usage[body_part] = part_usage.get(body_part, 0) + 1
        target = list(prev)
        target[param_idx] = clip_param(canonical_val, param_idx)

        samples.append({
            "id": make_id(),
            "category": "single_feature",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": None,
                "template_id": f"D_{(idx % len(TEMPLATES_D)):02d}",
                "intensity": None,
                "edge_case": None,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category E — Single Feature + Intensity
# ---------------------------------------------------------------------------

TEMPLATES_E = [
    "{verb} the {body_part} {intensity}",
    "{intensity} {verb} the {body_part}",
    "make the {body_part} {verb_ing} {intensity}",
    "{verb} the {body_part} just {intensity}",
    "very {state} {body_part}",
    "{intensity} {state} {body_part}",
    "the {body_part} should be {intensity} {state}",
    "get the {body_part} {intensity} {verb_ing}",
    "{body_part} {intensity} {state}",
    "make the {body_part} {intensity} more {state}",
    "{intensity} {body_part} {state}",
    "{body_part} only {intensity} {state}",
    "make the {body_part} {intensity} {verb_ing}",
    "{verb} the {body_part} {intensity} please",
    "a {intensity} {body_part} {verb}",
]


def compute_feature_intensity(param_idx, canonical_val, modifier):
    lo, hi = PARAM_RANGES[param_idx]
    midpoint = (lo + hi) / 2.0
    scale = INTENSITY_SCALE[modifier]
    v = midpoint + scale * (canonical_val - midpoint)
    return clip_param(v, param_idx)


def gen_feature_intensity(n, seen_keys):
    samples = []
    verbs = list(VERB_TO_PARAM.keys())
    intensities = list(INTENSITY_SCALE.keys())
    intensity_usage = {k: 0 for k in intensities}
    idx = 0

    while len(samples) < n:
        verb_key = random.choice(verbs)
        param_idx, canonical_val = VERB_TO_PARAM[verb_key]
        info = VERB_INFO.get(verb_key, {
            "body_part": PARAM_NAMES[param_idx],
            "verb_ing": verb_key + "ing",
            "state": verb_key,
            "param": param_idx,
        })
        body_part = info["body_part"]

        max_allowed = int(n * 0.30)
        valid_intensities = [k for k in intensities if intensity_usage[k] < max_allowed]
        if not valid_intensities:
            valid_intensities = intensities
        modifier = random.choice(valid_intensities)

        template = random.choice(TEMPLATES_E)
        verb_word = verb_key.split()[0] if " " in verb_key else verb_key
        text = template.format(
            verb=verb_word,
            body_part=body_part,
            verb_ing=info["verb_ing"],
            state=info["state"],
            intensity=modifier,
        )
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        intensity_usage[modifier] += 1

        target_val = compute_feature_intensity(param_idx, canonical_val, modifier)
        target = list(prev)
        target[param_idx] = target_val

        samples.append({
            "id": make_id(),
            "category": "feature_intensity",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": None,
                "template_id": f"E_{(idx % len(TEMPLATES_E)):02d}",
                "intensity": modifier,
                "edge_case": None,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category F — Direct Value Reference
# ---------------------------------------------------------------------------

TEMPLATES_F = [
    "{descriptor} {body_part}",
    "{body_part} {descriptor}",
    "make the {body_part} {descriptor}",
    "give me {descriptor} {body_part}",
    "the {body_part} should be {descriptor}",
    "set the {body_part} to {descriptor}",
    "I want {descriptor} {body_part}",
    "{body_part} at {descriptor} level",
    "make the {body_part} look {descriptor}",
    "put the {body_part} at {descriptor}",
]

DESCRIPTOR_PARAM_MAP = {
    "mouth":   0, "eyelid": 2, "tail": 5, "tongue": 6,
    "blush":   7, "pupil":  3, "ear": 4,  "eyebrow": 1,
}


def gen_direct_value(n, seen_keys):
    samples = []
    descriptor_list = list(DESCRIPTOR_TO_VALUE.items())
    idx = 0

    while len(samples) < n:
        (param_name, descriptor), value = random.choice(descriptor_list)
        param_idx = DESCRIPTOR_PARAM_MAP[param_name]
        template = random.choice(TEMPLATES_F)
        text = template.format(body_part=param_name, descriptor=descriptor)
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        target = list(prev)
        target[param_idx] = clip_param(value, param_idx)

        samples.append({
            "id": make_id(),
            "category": "direct_value",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": None,
                "template_id": f"F_{(idx % len(TEMPLATES_F)):02d}",
                "intensity": None,
                "edge_case": None,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category G — Relative Delta Adjustment
# ---------------------------------------------------------------------------

TEMPLATES_G = [
    "make the {body_part} {delta} more",
    "{verb} the {body_part} {delta}",
    "more {state}",
    "less {state}",
    "increase the {body_part}",
    "decrease the {body_part}",
    "the {body_part} a bit {delta}",
    "add more {state}",
    "a little more {state}",
    "make the {emotion} stronger",
    "{delta} {body_part}",
    "push the {body_part} {delta}",
    "{body_part} a little {delta}",
    "slightly {delta} {body_part}",
    "turn up the {body_part}",
    "turn down the {body_part}",
]

PARAM_STATES = {
    0: "smile",         1: "eyebrow raise",   2: "eye closure",
    3: "pupil dilation", 4: "ear droop",      5: "tail wag",
    6: "tongue",        7: "blush",           8: "head tilt",
}


def gen_relative_delta(n, seen_keys):
    samples = []
    deltas = list(DELTA_MAP.items())
    emotions = [e for e in PRESETS.keys() if e != "neutral"]
    n_boundary = max(1, int(n * 0.10))
    idx = 0

    while len(samples) < n:
        param_idx = random.randint(0, 8)
        param_name = PARAM_NAMES[param_idx]
        state = PARAM_STATES[param_idx]
        delta_word, delta_val = random.choice(deltas)

        prev = sample_previous_state("non_neutral")

        is_boundary = idx < n_boundary
        if is_boundary:
            lo, hi = PARAM_RANGES[param_idx]
            prev[param_idx] = hi if delta_val > 0 else lo

        new_val = clip_param(prev[param_idx] + delta_val, param_idx)
        if abs(new_val - prev[param_idx]) < 0.05 and not is_boundary:
            continue

        verb = "wag" if param_idx == 5 else "adjust"
        emotion_word = rand_emotion_word(random.choice(emotions))
        template = random.choice(TEMPLATES_G)
        text = template.format(
            body_part=param_name, delta=delta_word,
            state=state, verb=verb,
            emotion=emotion_word,
        )
        if len(text) > 120:
            continue
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        target = list(prev)
        target[param_idx] = clip_param(prev[param_idx] + delta_val, param_idx)

        samples.append({
            "id": make_id(),
            "category": "relative_delta",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": None,
                "template_id": f"G_{(idx % len(TEMPLATES_G)):02d}",
                "intensity": None,
                "edge_case": "EC-2_boundary" if is_boundary else None,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category H — Negation / Zero-Out
# ---------------------------------------------------------------------------

TEMPLATES_H = [
    "stop {verb_ing} the {body_part}",
    "no {body_part}",
    "remove the {body_part}",
    "don't {verb} the {body_part}",
    "hide the {body_part}",
    "{body_part} should stop {verb_ing}",
    "get rid of the {body_part}",
    "turn off the {body_part}",
    "zero out the {body_part}",
    "clear the {body_part}",
    "{body_part} off",
    "stop the {body_part}",
    "undo the {body_part}",
    "reset the {body_part}",
    "no more {body_part}",
]

NEGATE_VERB_INFO = {
    "stop wagging":    {"verb": "wag",       "verb_ing": "wagging",      "body_part": "tail"},
    "no tongue":       {"verb": "stick out", "verb_ing": "sticking out", "body_part": "tongue"},
    "no blush":        {"verb": "blush",     "verb_ing": "blushing",     "body_part": "blush"},
    "don't tilt":      {"verb": "tilt",      "verb_ing": "tilting",      "body_part": "head"},
    "relax eyebrows":  {"verb": "raise",     "verb_ing": "raising",      "body_part": "eyebrows"},
    "stop frowning":   {"verb": "frown",     "verb_ing": "frowning",     "body_part": "mouth"},
    "open eyes":       {"verb": "close",     "verb_ing": "closing",      "body_part": "eyes"},
    "flatten ears":    {"verb": "droop",     "verb_ing": "drooping",     "body_part": "ears"},
    "close mouth":     {"verb": "open",      "verb_ing": "opening",      "body_part": "mouth"},
    "hide tongue":     {"verb": "show",      "verb_ing": "showing",      "body_part": "tongue"},
    "stop blush":      {"verb": "blush",     "verb_ing": "blushing",     "body_part": "blush"},
    "stop tail":       {"verb": "wag",       "verb_ing": "wagging",      "body_part": "tail"},
    "straighten head": {"verb": "tilt",      "verb_ing": "tilting",      "body_part": "head"},
}


def gen_negation(n, seen_keys):
    samples = []
    negate_keys = list(NEGATE_MAP.keys())
    n_trivial_max = int(n * 0.15)
    n_trivial = 0
    idx = 0

    while len(samples) < n:
        negate_key = random.choice(negate_keys)
        param_idx, zero_val = NEGATE_MAP[negate_key]
        lo, hi = PARAM_RANGES[param_idx]

        prev = sample_previous_state("non_neutral")

        if lo < 0:
            is_active = abs(prev[param_idx]) > 0.2
        else:
            is_active = prev[param_idx] > 0.2

        is_trivial = not is_active

        if is_trivial and n_trivial >= n_trivial_max:
            # Force the feature to be active
            if lo < 0:
                prev[param_idx] = clip_param(random.choice([-0.6, 0.6]), param_idx)
            else:
                prev[param_idx] = clip_param(random.uniform(0.4, 0.9), param_idx)
            is_trivial = False

        info = NEGATE_VERB_INFO.get(negate_key, {
            "verb": "stop",
            "verb_ing": "doing",
            "body_part": PARAM_NAMES[param_idx],
        })
        template = random.choice(TEMPLATES_H)
        text = template.format(
            verb=info["verb"],
            verb_ing=info["verb_ing"],
            body_part=info["body_part"],
        )
        if len(text) > 120:
            continue
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        if is_trivial:
            n_trivial += 1

        target = list(prev)
        target[param_idx] = clip_param(zero_val, param_idx)

        samples.append({
            "id": make_id(),
            "category": "negation",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": None,
                "template_id": f"H_{(idx % len(TEMPLATES_H)):02d}",
                "intensity": None,
                "edge_case": "EC-6_trivial_negation" if is_trivial else None,
                "trivial_negation": is_trivial,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category I — Multi-Feature Compound
# ---------------------------------------------------------------------------

TEMPLATES_I = [
    "{feature_1} and {feature_2}",
    "{feature_1} with {feature_2}",
    "{feature_1} but also {feature_2}",
    "both {feature_1} and {feature_2}",
    "{feature_1} plus {feature_2}",
    "{feature_1} while also {feature_2}",
    "{feature_1} together with {feature_2}",
    "{feature_1} and at the same time {feature_2}",
]

FEATURE_PHRASES = {
    "wag":              "wag the tail",
    "smile":            "smile",
    "frown":            "frown",
    "pant":             "pant",
    "blush":            "blush",
    "squint":           "squint",
    "raise eyebrows":   "raise the eyebrows",
    "furrow brows":     "furrow the brows",
    "droop ears":       "droop the ears",
    "perk ears":        "perk the ears",
    "dilate pupils":    "dilate the pupils",
    "constrict pupils": "constrict the pupils",
    "open eyes":        "open the eyes",
    "close eyes":       "close the eyes",
    "widen eyes":       "widen the eyes",
    "open mouth":       "open the mouth",
    "close mouth":      "close the mouth",
    "stick out tongue": "stick out the tongue",
    "tilt left":        "tilt left",
    "tilt right":       "tilt right",
}


def gen_multi_feature(n, seen_keys):
    samples = []
    verb_keys = list(VERB_TO_PARAM.keys())
    idx = 0

    while len(samples) < n:
        k1, k2 = random.sample(verb_keys, 2)
        p1, v1 = VERB_TO_PARAM[k1]
        p2, v2 = VERB_TO_PARAM[k2]
        if p1 == p2:
            continue

        f1 = FEATURE_PHRASES.get(k1, k1)
        f2 = FEATURE_PHRASES.get(k2, k2)
        template = random.choice(TEMPLATES_I)
        text = template.format(feature_1=f1, feature_2=f2)
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        target = list(prev)
        target[p1] = clip_param(v1, p1)
        target[p2] = clip_param(v2, p2)

        samples.append({
            "id": make_id(),
            "category": "multi_feature",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": None,
                "template_id": f"I_{(idx % len(TEMPLATES_I)):02d}",
                "intensity": None,
                "edge_case": None,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category J — Blend Two Emotions
# ---------------------------------------------------------------------------

TEMPLATES_J = [
    "{emotion_a} but also {emotion_b}",
    "{emotion_a} and {emotion_b} at the same time",
    "mostly {emotion_a} with a bit of {emotion_b}",
    "half {emotion_a} half {emotion_b}",
    "{emotion_a} mixed with {emotion_b}",
    "between {emotion_a} and {emotion_b}",
    "{emotion_a} but slightly {emotion_b}",
    "a mix of {emotion_a} and {emotion_b}",
]

BLEND_WEIGHTS = {
    0: (0.55, 0.45),
    1: (0.55, 0.45),
    2: (0.75, 0.25),
    3: (0.50, 0.50),
    4: (0.50, 0.50),
    5: (0.60, 0.40),
    6: (0.70, 0.30),
    7: (0.55, 0.45),
}


def gen_blend_emotion(n, seen_keys):
    samples = []
    emotions = list(PRESETS.keys())
    idx = 0

    while len(samples) < n:
        ea, eb = random.sample(emotions, 2)
        ew_a = rand_emotion_word(ea)
        ew_b = rand_emotion_word(eb)
        t_idx = random.randint(0, len(TEMPLATES_J) - 1)
        template = TEMPLATES_J[t_idx]
        text = template.format(emotion_a=ew_a, emotion_b=ew_b)
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        wa, wb = BLEND_WEIGHTS[t_idx]
        pa = PRESETS[ea]
        pb = PRESETS[eb]
        target = [clip_param(wa * a + wb * b, i) for i, (a, b) in enumerate(zip(pa, pb))]

        samples.append({
            "id": make_id(),
            "category": "blend_emotion",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": f"{ea}+{eb}",
                "template_id": f"J_{t_idx:02d}",
                "intensity": None,
                "edge_case": None,
                "blend_weights": [wa, wb],
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category K — Narrative / Scenario
# ---------------------------------------------------------------------------

SCENARIO_TEMPLATES = {
    "treat":        [
        "the {subject} just got a treat",
        "imagine the {subject} receiving a treat",
        "treat time reaction",
        "the {subject} is getting a treat",
        "a treat just appeared",
        "what if the {subject} got a treat",
        "the {subject} sees a treat",
        "treat incoming",
        "snack time for the {subject}",
        "the {subject} earned a treat",
    ],
    "door":         [
        "someone is at the door",
        "imagine the {subject} hearing the doorbell",
        "doorbell ring reaction",
        "the {subject} is hearing the door",
        "the doorbell just rang",
        "what if someone knocked on the door",
        "a knock at the door",
        "door sound reaction",
        "the {subject} hears the door",
    ],
    "squirrel":     [
        "the {subject} sees a squirrel",
        "imagine the {subject} spotting a squirrel",
        "squirrel spotted",
        "the {subject} is chasing a squirrel",
        "a squirrel just ran by",
        "what if the {subject} saw a squirrel",
        "squirrel alert",
        "there's a squirrel outside",
    ],
    "nap time":     [
        "it's nap time",
        "imagine the {subject} ready for a nap",
        "nap time reaction",
        "the {subject} is napping",
        "nap time just arrived",
        "what if the {subject} was napping",
        "time to sleep",
        "the {subject} needs a nap",
        "bedtime for the {subject}",
    ],
    "thunder":      [
        "thunder just happened",
        "imagine the {subject} hearing thunder",
        "thunder reaction",
        "the {subject} is scared of thunder",
        "a loud boom just happened",
        "what if there was thunder outside",
        "the {subject} hears thunder",
        "scary loud noise",
        "thunderstorm reaction",
    ],
    "lost toy":     [
        "the {subject} lost its toy",
        "imagine the {subject} losing a toy",
        "lost toy reaction",
        "the {subject} is looking for its toy",
        "the toy is missing",
        "what if the {subject} lost something",
        "toy gone reaction",
        "the {subject} can't find its ball",
    ],
    "belly rubs":   [
        "getting belly rubs",
        "imagine the {subject} getting belly rubs",
        "belly rub reaction",
        "the {subject} is getting belly rubs",
        "belly rubs just started",
        "what if the {subject} got belly rubs",
        "the {subject} is getting pet",
        "petting time",
        "someone is scratching the {subject}",
    ],
    "vet":          [
        "the vet just walked in",
        "imagine the {subject} at the vet",
        "vet visit reaction",
        "the {subject} is at the vet",
        "vet appointment just started",
        "what if the {subject} saw the vet",
        "doctor visit",
        "the {subject} smells the vet",
    ],
    "fetch":        [
        "playing fetch",
        "imagine the {subject} playing fetch",
        "fetch time reaction",
        "the {subject} is playing fetch",
        "fetch just started",
        "what if the {subject} was playing fetch",
        "ball toss time",
        "the {subject} is chasing the ball",
        "fetch ball thrown",
    ],
    "woke up":      [
        "just woke up",
        "imagine the {subject} just waking up",
        "waking up reaction",
        "the {subject} is just waking up",
        "morning just arrived",
        "what if the {subject} just woke up",
        "the {subject} yawns and stretches",
        "morning sleepiness",
    ],
    "new dog":      [
        "meeting a new dog",
        "imagine the {subject} meeting another dog",
        "new dog encounter",
        "the {subject} is meeting a new dog",
        "a new dog just arrived",
        "what if the {subject} met a new dog",
        "unfamiliar dog nearby",
        "strange dog encounter",
    ],
    "owner home":   [
        "owner just came home",
        "imagine the {subject} seeing its owner arrive",
        "owner arrival reaction",
        "the {subject} is greeting its owner",
        "the owner just walked in",
        "what if the {subject} saw its owner return",
        "owner returns",
        "my person is home",
        "the {subject} sees its human",
    ],
    "bath time":    [
        "bath time just started",
        "imagine the {subject} at bath time",
        "bath time reaction",
        "the {subject} is getting a bath",
        "bath time just happened",
        "what if the {subject} had to take a bath",
        "the {subject} is being washed",
        "grooming time",
    ],
    "walk":         [
        "going for a walk",
        "imagine the {subject} on a walk",
        "walk time reaction",
        "the {subject} is going for a walk",
        "walk time just started",
        "what if the {subject} went for a walk",
        "leash time",
        "outdoor adventure begins",
        "the {subject} sees the leash",
    ],
    "stranger":     [
        "a stranger just appeared",
        "imagine the {subject} seeing a stranger",
        "stranger encounter",
        "the {subject} is meeting a stranger",
        "a new person just arrived",
        "what if the {subject} saw a stranger",
        "unfamiliar person nearby",
        "unknown visitor",
    ],
    "cuddle":       [
        "getting cuddles",
        "imagine the {subject} being cuddled",
        "cuddle time reaction",
        "the {subject} is being cuddled",
        "cuddle time just started",
        "what if the {subject} got cuddles",
        "being held close",
        "snuggle time",
        "the {subject} is being hugged",
    ],
    "scolded":      [
        "just got scolded",
        "imagine the {subject} being scolded",
        "scolding reaction",
        "the {subject} just got in trouble",
        "getting in trouble just happened",
        "what if the {subject} got scolded",
        "the {subject} did something bad",
        "owner is upset at the {subject}",
    ],
    "waiting food": [
        "waiting for food",
        "imagine the {subject} waiting for dinner",
        "waiting for food reaction",
        "the {subject} is waiting for its meal",
        "dinner time is approaching",
        "what if the {subject} was waiting for food",
        "the {subject} is hungry",
        "feeding time soon",
    ],
}


def gen_narrative(n, seen_keys):
    samples = []
    scenarios = list(SCENARIO_MAP.keys())
    preset_pool = {**PRESETS, **EXTENDED_PRESETS}
    idx = 0

    while len(samples) < n:
        scenario = random.choice(scenarios)
        subj = rand_subject()
        templates_for_scenario = SCENARIO_TEMPLATES.get(scenario, [
            f"the {subj} {scenario}",
        ])
        template = random.choice(templates_for_scenario)
        text = template.format(subject=subj)
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        implied_emotion = SCENARIO_MAP[scenario]
        target = add_noise(preset_pool[implied_emotion])

        samples.append({
            "id": make_id(),
            "category": "narrative",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": implied_emotion,
                "template_id": f"K_{(idx % 10):02d}",
                "intensity": None,
                "edge_case": None,
                "scenario": scenario,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category L — Reset / Neutral
# ---------------------------------------------------------------------------

RESET_TEMPLATES = [
    "reset",
    "go back to normal",
    "neutral",
    "default",
    "undo that",
    "reset everything",
    "back to neutral",
    "calm down",
    "return to normal",
    "start over",
    "restore defaults",
    "clear everything",
    "reset the {subject}",
    "make the {subject} neutral",
    "put the {subject} back to normal",
    "default face",
    "normal expression",
    "go neutral",
    "no expression",
    "blank face",
    "base state",
    "original state",
    "erase all emotions",
    "remove all expressions",
    "back to baseline",
]


def gen_reset(n, seen_keys):
    samples = []
    idx = 0

    while len(samples) < n:
        subj = rand_subject()
        template = random.choice(RESET_TEMPLATES)
        text = template.format(subject=subj) if "{subject}" in template else template
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        is_calm = "calm" in text
        if is_calm:
            target = [clip_param(v + random.uniform(-0.03, 0.03), i)
                      for i, v in enumerate(PRESETS["neutral"])]
        else:
            target = list(PRESETS["neutral"])

        # R13: verify within 0.05 of neutral
        for i, (t, neu) in enumerate(zip(target, PRESETS["neutral"])):
            assert abs(t - neu) <= 0.05 + 1e-6

        samples.append({
            "id": make_id(),
            "category": "reset",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": "neutral",
                "template_id": f"L_{(idx % len(RESET_TEMPLATES)):02d}",
                "intensity": None,
                "edge_case": None,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category M — Hold / Preserve Partial State
# ---------------------------------------------------------------------------

TEMPLATES_M = [
    "keep {feature_1} but change {feature_2}",
    "same {feature_1} but {action} the {body_part_2}",
    "maintain {feature_1} while {verb_ing_2} {body_part_2}",
    "everything the same but {action} the {body_part_2}",
    "keep the {body_part_1} but {verb_2} the {body_part_2}",
    "{feature_1} stays the same, {action} {feature_2}",
]

HOLD_FEATURE_NAMES = {
    0: "the smile",    1: "the eyebrows",  2: "the eyes",
    3: "the pupils",   4: "the ears",      5: "the tail",
    6: "the tongue",   7: "the blush",     8: "the head tilt",
}

HOLD_ACTIONS = {
    0: ("smile",       "open",        "smiling"),
    1: ("raise",       "lower",       "raising"),
    2: ("open",        "close",       "opening"),
    3: ("dilate",      "constrict",   "dilating"),
    4: ("droop",       "perk",        "drooping"),
    5: ("wag",         "still",       "wagging"),
    6: ("extend",      "hide",        "extending"),
    7: ("blush",       "remove",      "blushing"),
    8: ("tilt",        "straighten",  "tilting"),
}

HOLD_TARGET_VALUES = {
    0: 0.7, 1: 0.6, 2: 0.0, 3: 0.7, 4: 0.7,
    5: 0.8, 6: 0.8, 7: 0.7, 8: 0.4,
}


def gen_hold_partial(n, seen_keys):
    samples = []
    idx = 0

    while len(samples) < n:
        p1, p2 = random.sample(range(9), 2)
        template = random.choice(TEMPLATES_M)
        f1 = HOLD_FEATURE_NAMES[p1]
        f2 = HOLD_FEATURE_NAMES[p2]
        bp1 = PARAM_NAMES[p1]
        bp2 = PARAM_NAMES[p2]
        action2, alt2, ving2 = HOLD_ACTIONS[p2]

        text = template.format(
            feature_1=f1, feature_2=f2,
            body_part_1=bp1, body_part_2=bp2,
            action=action2, verb_2=action2, verb_ing_2=ving2,
        )
        if len(text) > 120:
            continue
        prev = sample_previous_state("non_neutral")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        target = list(prev)
        target[p2] = clip_param(HOLD_TARGET_VALUES[p2], p2)

        samples.append({
            "id": make_id(),
            "category": "hold_partial",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": None,
                "template_id": f"M_{(idx % len(TEMPLATES_M)):02d}",
                "intensity": None,
                "edge_case": None,
                "held_param": PARAM_NAMES[p1],
                "changed_param": PARAM_NAMES[p2],
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category N — Tilt Only
# ---------------------------------------------------------------------------

TEMPLATES_N = [
    "tilt {direction}",
    "lean {direction}",
    "head tilt {direction}",
    "tilt the head {intensity} {direction}",
    "turn the head {direction}",
    "look {direction}",
]

TILT_INTENSITY_WORDS = ["slightly", "a little", "gently", "more", "fully"]


def gen_tilt_only(n, seen_keys):
    samples = []
    tilt_phrases = list(TILT_VALUES.items())
    directions = ["left", "right", "slightly left", "slightly right", "straight"]
    idx = 0

    while len(samples) < n:
        phrase, tilt_val = random.choice(tilt_phrases)
        if "left" in phrase:
            direction = "left"
        elif "right" in phrase:
            direction = "right"
        else:
            direction = "straight"

        intensity = random.choice(TILT_INTENSITY_WORDS)
        template = random.choice(TEMPLATES_N)
        text = template.format(direction=direction, intensity=intensity)
        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        target = list(prev)
        target[8] = clip_param(tilt_val, 8)

        samples.append({
            "id": make_id(),
            "category": "tilt_only",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": None,
                "template_id": f"N_{(idx % len(TEMPLATES_N)):02d}",
                "intensity": None,
                "edge_case": "EC-5_default_tilt" if phrase == "head tilt" else None,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Category O — Affectionate
# ---------------------------------------------------------------------------

TEMPLATES_O = [
    "look {emotion} for me",
    "show me your {emotion} face",
    "give me a {feature_action}",
    "let me see {emotion} eyes",
    "can you {feature_action}",
    "be a {emotion} puppy",
    "show me how {emotion} you are",
    "do your {emotion} face",
]

FEATURE_ACTIONS_LIST = [
    ("smile",        0, 0.8),
    ("wag",          5, 0.85),
    ("blush",        7, 0.7),
    ("pant",         6, 0.85),
    ("big smile",    0, 0.9),
    ("wag your tail", 5, 0.85),
    ("stick out your tongue", 6, 0.9),
    ("raise your eyebrows", 1, 0.7),
]


def gen_affectionate(n, seen_keys):
    samples = []
    emotions = [e for e in PRESETS.keys() if e != "neutral"]
    idx = 0

    while len(samples) < n:
        use_feature = random.random() < 0.4
        template = random.choice(TEMPLATES_O)

        if "{feature_action}" in template and use_feature:
            fa_name, fa_param, fa_val = random.choice(FEATURE_ACTIONS_LIST)
            text = template.format(feature_action=fa_name, emotion="happy")
            is_feature = True
        else:
            emotion = random.choice(emotions)
            ew = rand_emotion_word(emotion)
            fa_param, fa_val = None, None
            text = template.format(emotion=ew, feature_action=f"be {ew}")
            is_feature = False
            found_emotion = emotion

        if len(text) > 120:
            continue
        prev = sample_previous_state("any")
        key = make_sample_key(text, prev)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        if is_feature and fa_param is not None:
            target = list(prev)
            target[fa_param] = clip_param(fa_val, fa_param)
            delegate_emotion = None
        else:
            target = add_noise(PRESETS[found_emotion])
            delegate_emotion = found_emotion

        samples.append({
            "id": make_id(),
            "category": "affectionate",
            "input_text": text,
            "target_params": target,
            "previous_state": prev,
            "metadata": {
                "emotion": delegate_emotion,
                "template_id": f"O_{(idx % len(TEMPLATES_O)):02d}",
                "intensity": None,
                "edge_case": None,
            },
        })
        idx += 1

    return samples


# ---------------------------------------------------------------------------
# Stratified split
# ---------------------------------------------------------------------------

def stratified_split(all_samples, train_ratio=0.8, val_ratio=0.1):
    by_cat = defaultdict(list)
    for s in all_samples:
        by_cat[s["category"]].append(s)

    train, val, test = [], [], []
    for cat, items in by_cat.items():
        random.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    return train, val, test


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    random.seed(42)
    print("Starting dataset generation (seed=42)...")
    print(f"Target: {sum(CATEGORY_COUNTS.values()):,} total samples\n")

    out_base = Path("/Users/saravananar/git/dog/data/generated")
    cat_dir = out_base / "categories"
    cat_dir.mkdir(parents=True, exist_ok=True)

    # Per-category deduplication keys (text, prev_hash) — R9
    all_samples = []

    generators = [
        ("pure_preset",       gen_pure_preset),
        ("intensity_preset",  gen_intensity_preset),
        ("extended_emotion",  gen_extended_emotion),
        ("single_feature",    gen_single_feature),
        ("feature_intensity", gen_feature_intensity),
        ("direct_value",      gen_direct_value),
        ("relative_delta",    gen_relative_delta),
        ("negation",          gen_negation),
        ("multi_feature",     gen_multi_feature),
        ("blend_emotion",     gen_blend_emotion),
        ("narrative",         gen_narrative),
        ("reset",             gen_reset),
        ("hold_partial",      gen_hold_partial),
        ("tilt_only",         gen_tilt_only),
        ("affectionate",      gen_affectionate),
    ]

    # Global seen_keys for cross-category dedup (R9 as a best-effort check)
    global_seen_keys = set()

    for cat_name, gen_fn in generators:
        n = CATEGORY_COUNTS[cat_name]
        print(f"  Generating {cat_name:22s} ({n:5d} samples)...", end=" ", flush=True)

        # Category-local seen keys — allows same text with different prev_state
        cat_seen_keys = set()
        samples = gen_fn(n, cat_seen_keys)

        # Validate
        valid = [s for s in samples if validate_sample(s)]
        dropped = len(samples) - len(valid)
        if dropped:
            print(f"[{dropped} dropped] ", end="")

        # Save category file
        cat_file = cat_dir / f"{cat_name}.json"
        with open(cat_file, "w") as f:
            json.dump(valid, f, indent=2)

        all_samples.extend(valid)
        print(f"done → {len(valid):5d} valid")

    print(f"\nTotal samples generated: {len(all_samples):,}")

    # Split
    print("\nSplitting 80/10/10 stratified by category...")
    train, val, test = stratified_split(all_samples)
    print(f"  train: {len(train):,}")
    print(f"  val:   {len(val):,}")
    print(f"  test:  {len(test):,}")

    for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
        out_file = out_base / f"{split_name}.json"
        with open(out_file, "w") as f:
            json.dump(split_data, f, indent=2)
        print(f"  Saved {out_file}")

    print("\n--- Summary: counts per category per split ---")
    train_counts = Counter(s["category"] for s in train)
    val_counts   = Counter(s["category"] for s in val)
    test_counts  = Counter(s["category"] for s in test)

    print(f"{'Category':<24} {'Train':>7} {'Val':>7} {'Test':>7} {'Total':>7}")
    print("-" * 57)
    grand_total = 0
    for cat in CATEGORY_COUNTS:
        tr = train_counts.get(cat, 0)
        vl = val_counts.get(cat, 0)
        te = test_counts.get(cat, 0)
        total = tr + vl + te
        grand_total += total
        print(f"{cat:<24} {tr:>7} {vl:>7} {te:>7} {total:>7}")
    print("-" * 57)
    print(f"{'TOTAL':<24} {len(train):>7} {len(val):>7} {len(test):>7} {grand_total:>7}")
    print("\nDataset generation complete!")


if __name__ == "__main__":
    main()
