# Dataset Generator Plan

## Overview

The dataset generator produces synthetic training data of `(input_text, previous_state, target_params)` triples.
Every sample teaches the model how one natural language command maps to 9 float parameters controlling the SVG dog.

---

## Parameter Reference

| # | Name | Range | Meaning |
|---|---|---|---|
| 0 | mouth | [-1, 1] | -1 = deep frown, 0 = neutral, 1 = big smile |
| 1 | eyebrow | [-1, 1] | -1 = angry/furrowed, 0 = neutral, 1 = raised/worried |
| 2 | eyelid | [0, 1] | 0 = fully open, 1 = fully closed |
| 3 | pupil | [0, 1] | 0 = tiny, 1 = dilated/wide |
| 4 | ear | [-1, 1] | -1 = perked/alert, 0 = neutral, 1 = droopy/sad |
| 5 | tail | [0, 1] | 0 = still, 1 = wagging fast |
| 6 | tongue | [0, 1] | 0 = hidden, 1 = fully out |
| 7 | blush | [0, 1] | 0 = none, 1 = visible |
| 8 | tilt | [-1, 1] | -1 = tilt left, 0 = straight, 1 = tilt right |

---

## Emotion Presets

```python
PRESETS = {
    "happy":     [0.8,  0.2,  0.15, 0.6,  0.2,  0.9,  0.9,  0.5,  0.15],
    "angry":     [-0.9,-0.85, 0.25, 0.3, -0.5,  0.0,  0.0,  0.0, -0.1 ],
    "sad":       [-0.7, 0.7,  0.35, 0.7,  0.8,  0.0,  0.0,  0.0, -0.2 ],
    "excited":   [1.0,  0.4,  0.0,  0.9, -0.3,  1.0,  1.0,  0.3,  0.25],
    "sleepy":    [0.1,  0.3,  0.85, 0.3,  0.6,  0.05, 0.0,  0.0, -0.15],
    "surprised": [0.2,  0.6,  0.0,  1.0, -0.7,  0.5,  0.0,  0.2,  0.3 ],
    "neutral":   [0.15, 0.0,  0.0,  0.5,  0.0,  0.2,  0.0,  0.0,  0.0 ],
    "scared":    [-0.3, 0.8,  0.1,  0.9,  0.9,  0.0,  0.0,  0.0, -0.3 ],
    "confused":  [0.0,  0.5,  0.1,  0.7,  0.3,  0.1,  0.0,  0.0,  0.5 ],
    "loving":    [0.6,  0.2,  0.3,  0.8,  0.2,  0.7,  0.3,  0.8,  0.1 ],
    "playful":   [0.9,  0.3,  0.0,  0.7, -0.4,  1.0,  0.8,  0.2,  0.35],
    "disgusted": [-0.5,-0.4,  0.3,  0.2, -0.2,  0.0,  0.4,  0.0, -0.15],
}

EXTENDED_PRESETS = {
    "calm":        [0.2,  0.0,  0.1,  0.45, 0.0,  0.1,  0.0,  0.0,  0.0 ],
    "shy":         [0.2,  0.3,  0.2,  0.5,  0.3,  0.1,  0.0,  0.6, -0.25],
    "anxious":     [-0.1, 0.6,  0.15, 0.75, 0.5,  0.0,  0.0,  0.0, -0.2 ],
    "bored":       [0.0,  0.1,  0.4,  0.35, 0.2,  0.05, 0.0,  0.0,  0.0 ],
    "proud":       [0.5, -0.1,  0.05, 0.55,-0.3,  0.4,  0.0,  0.0,  0.1 ],
    "guilty":      [-0.4, 0.5,  0.25, 0.6,  0.7,  0.0,  0.0,  0.1, -0.35],
    "embarrassed": [0.1,  0.4,  0.2,  0.5,  0.4,  0.1,  0.0,  0.8, -0.1 ],
}
```

---

## Input Categories

---

### Category A — Pure Emotion Preset (14%)

User names a single emotion. All 9 params are overridden by the preset.

**Examples:**
```
"happy"
"make the dog sad"
"show me angry"
"go excited"
"be playful"
"surprised face"
"neutral"
"disgusted"
```

**Target computation:**
```python
target = PRESETS[emotion]
# Add small noise: each param += uniform(-0.04, 0.04), clip to range
```

**Previous state:** Randomly sampled from any other preset ± noise.
Model must learn to override prior state entirely for whole-emotion commands.

**Templates (10):**
```
"{emotion}"
"make the dog {emotion}"
"show me {emotion}"
"go {emotion}"
"be {emotion}"
"{emotion} face"
"look {emotion}"
"the dog is {emotion}"
"dog should look {emotion}"
"make it {emotion}"
```

---

### Category B — Intensity-Scaled Preset (12%)

Emotion word qualified by an intensity modifier. Interpolates between neutral and preset.

**Examples:**
```
"very happy"
"slightly sad"
"extremely angry"
"barely sleepy"
"fully excited"
"a little confused"
"super playful"
"moderately surprised"
```

**Intensity scale values:**
```python
INTENSITY_SCALE = {
    "very": 1.3,       "extremely": 1.6,  "super": 1.4,
    "slightly": 0.4,   "barely": 0.2,     "a little": 0.35,
    "somewhat": 0.5,   "moderately": 0.6, "partially": 0.55,
    "fully": 1.0,      "completely": 1.0, "deeply": 1.2,
    "heavily": 1.2,    "gently": 0.3,     "halfway": 0.5,
    "almost": 0.85,    "nearly": 0.8,
}
```

**Target computation:**
```python
base    = PRESETS[emotion]
scale   = INTENSITY_SCALE[modifier]
neutral = PRESETS["neutral"]
if scale <= 1.0:
    target[i] = neutral[i] + scale * (base[i] - neutral[i])
else:
    target[i] = base[i] + (scale - 1.0) * (range_max[i] - base[i])
# clip to valid range per param
```

**Previous state:** Same as Category A.

**Templates (12):**
```
"{intensity} {emotion}"
"make the dog {intensity} {emotion}"
"look {intensity} {emotion}"
"be {intensity} {emotion}"
"the dog is {intensity} {emotion}"
"go {intensity} {emotion}"
"{intensity} {emotion} face"
"show me {intensity} {emotion}"
"make it {intensity} {emotion}"
"only {intensity} {emotion}"
"just a {intensity} {emotion}"
"dog looks {intensity} {emotion}"
```

---

### Category C — Extended / Unnamed Emotion (5%)

Emotion words not in the 12 primary presets but in the vocabulary.
Uses pseudo-presets defined in EXTENDED_PRESETS.

**Examples:**
```
"calm"
"make the dog look shy"
"anxious"
"the dog feels guilty"
"bored"
"proud dog"
"embarrassed"
```

**Target computation:**
```python
target = EXTENDED_PRESETS[emotion]
# Add small noise same as Category A
```

**Previous state:** Same as Category A.

**Templates (8):**
```
"{extended_emotion}"
"make the dog look {extended_emotion}"
"be {extended_emotion}"
"dog is {extended_emotion}"
"go {extended_emotion}"
"{extended_emotion} dog"
"show me {extended_emotion}"
"the dog feels {extended_emotion}"
```

---

### Category D — Single Feature Imperative (9%)

Direct action verb targeting one body part. Only that parameter changes.
All other params are inherited from previous_state.

**Examples:**
```
"wag the tail"
"smile"
"frown"
"stick out the tongue"
"blush"
"raise the eyebrows"
"droop the ears"
"open the eyes"
"close the eyes"
"perk the ears"
"squint"
"dilate the pupils"
"tilt left"
"tilt right"
"pant"
```

**Verb → Param → Canonical Value:**
```python
VERB_TO_PARAM = {
    "wag":              ("tail",    0.85),
    "smile":            ("mouth",   0.8 ),
    "frown":            ("mouth",  -0.8 ),
    "pant":             ("tongue",  0.85),
    "stick out tongue": ("tongue",  0.9 ),
    "blush":            ("blush",   0.7 ),
    "squint":           ("eyelid",  0.6 ),
    "tilt left":        ("tilt",   -0.5 ),
    "tilt right":       ("tilt",    0.5 ),
    "raise eyebrows":   ("eyebrow", 0.7 ),
    "furrow brows":     ("eyebrow",-0.7 ),
    "droop ears":       ("ear",     0.8 ),
    "perk ears":        ("ear",    -0.5 ),
    "dilate pupils":    ("pupil",   0.85),
    "constrict pupils": ("pupil",   0.2 ),
    "open eyes":        ("eyelid",  0.0 ),
    "close eyes":       ("eyelid",  0.9 ),
    "widen eyes":       ("eyelid",  0.05),
    "open mouth":       ("mouth",   0.7 ),
    "close mouth":      ("mouth",   0.0 ),
}
```

**Target computation:**
```python
target = list(previous_state)   # inherit all
target[param_index] = canonical_value
```

**Previous state:** Randomly sampled from any preset. Non-target params stay unchanged.

**Templates (12):**
```
"{verb} the {body_part}"
"{verb} {body_part}"
"{body_part} {verb}"
"make the {body_part} {verb}"
"{verb} your {body_part}"
"get the {body_part} to {verb}"
"have the {body_part} {verb}"
"let the {body_part} {verb}"
"start {verb_ing} the {body_part}"
"put the {body_part} {state_descriptor}"
"{body_part} should {verb}"
"go ahead and {verb} the {body_part}"
```

---

### Category E — Single Feature + Intensity (7%)

Feature command with an intensity qualifier. Scales canonical value.

**Examples:**
```
"wag the tail slowly"
"smile a little"
"slightly frown"
"very wide eyes"
"barely blush"
"fully close the eyes"
"wag the tail fast"
"open the eyes wide"
```

**Target computation:**
```python
target = list(previous_state)
canonical = VERB_TO_PARAM[verb][1]
scale     = INTENSITY_SCALE[modifier]
midpoint  = (range_max + range_min) / 2
target[param_index] = midpoint + scale * (canonical - midpoint)
# clip to valid range
```

**Previous state:** Same as Category D.

**Templates (10):**
```
"{verb} the {body_part} {intensity}"
"{intensity} {verb} the {body_part}"
"make the {body_part} {verb} {intensity}"
"{verb} the {body_part} just {intensity}"
"very {state_descriptor} {body_part}"
"{intensity} {state_descriptor} {body_part}"
"the {body_part} should be {intensity} {state_descriptor}"
"get the {body_part} {intensity} {verb_ing}"
"{body_part} {intensity} {state_descriptor}"
"make the {body_part} {intensity} more {state_descriptor}"
```

---

### Category F — Direct Value Reference (5%)

User describes the desired endpoint using descriptive words that encode magnitude.
Only the referenced parameter changes.

**Examples:**
```
"tiny pupils"
"big wide eyes"
"half-closed eyes"
"big smile"
"slight frown"
"barely visible blush"
"fully wagging tail"
"tongue all the way out"
"no tongue"
"no blush"
"tail completely still"
"droopy ears"
"fully perked ears"
```

**Descriptor → Value:**
```python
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
```

**Target computation:**
```python
target = list(previous_state)
target[param_index] = DESCRIPTOR_TO_VALUE[(param, descriptor)]
```

**Previous state:** Same as Category D.

**Templates (8):**
```
"{descriptor} {body_part}"
"{body_part} {descriptor}"
"make the {body_part} {descriptor}"
"give me {descriptor} {body_part}"
"the {body_part} should be {descriptor}"
"{body_part} all the way {direction}"
"no {body_part}"
"{body_part} at maximum"
```

---

### Category G — Relative Delta Adjustment (9%)

Command modifies the current state by a relative amount.
Requires previous_state to be non-trivial (not neutral zeros).

**Examples:**
```
"smile more"
"wag tail faster"
"less angry"
"open the eyes a little more"
"increase the blush"
"decrease the tilt"
"raise the eyebrows higher"
"more tongue"
"wag faster"
"a bit more excited"
```

**Delta values:**
```python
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
```

**Target computation:**
```python
target = list(previous_state)
target[param_index] = clip(previous_state[param_index] + delta, range_min, range_max)
```

**Previous state:** MUST be non-neutral. Sampled from presets excluding neutral.

**Templates (10):**
```
"make the {body_part} {direction} more"
"{verb} the {body_part} {direction}"
"more {body_part_state}"
"less {body_part_state}"
"increase the {body_part}"
"decrease the {body_part}"
"the {body_part} a bit {more_or_less}"
"add more {body_part_state}"
"a little more {state}"
"make the {emotion} stronger"
```

---

### Category H — Negation / Zero-Out (6%)

Explicitly removes or neutralises a specific feature.
Target sets that feature to zero or neutral value.

**Examples:**
```
"stop wagging"
"no tongue"
"remove the blush"
"don't tilt"
"stop the tail"
"hide the tongue"
"no blush"
"flatten the ears"
"stop frowning"
"relax the eyebrows"
"eyes fully open"
```

**Zero-out mapping:**
```python
NEGATE_MAP = {
    "stop wagging":    ("tail",    0.0 ),
    "no tongue":       ("tongue",  0.0 ),
    "no blush":        ("blush",   0.0 ),
    "don't tilt":      ("tilt",    0.0 ),
    "relax eyebrows":  ("eyebrow", 0.0 ),
    "stop frowning":   ("mouth",   0.15),   # return to neutral mouth
    "open eyes":       ("eyelid",  0.0 ),
    "flatten ears":    ("ear",     0.0 ),
    "close mouth":     ("mouth",   0.0 ),
    "hide tongue":     ("tongue",  0.0 ),
    "stop blush":      ("blush",   0.0 ),
    "stop tail":       ("tail",    0.0 ),
    "straighten head": ("tilt",    0.0 ),
}
```

**Target computation:**
```python
target = list(previous_state)
target[param_index] = zero_value
```

**Previous state:** MUST have the targeted feature active
(e.g. tail > 0.3 for "stop wagging").

**Templates (8):**
```
"stop {verb_ing} the {body_part}"
"no {body_part_state}"
"remove the {body_part_state}"
"don't {verb} the {body_part}"
"hide the {body_part}"
"{body_part} should stop {verb_ing}"
"get rid of the {body_part_state}"
"turn off the {body_part_state}"
```

---

### Category I — Multi-Feature Compound (7%)

Two or more features changed in one command.
Each mentioned feature is applied; others inherit from previous_state.

**Examples:**
```
"smile and wag the tail"
"sad eyes and droopy ears"
"raise the eyebrows and open the eyes wide"
"blush and tilt the head right"
"perk the ears and wag the tail"
"stick out the tongue and blush"
"close the eyes and droop the ears"
```

**Target computation:**
```python
target = list(previous_state)
for (param_index, value) in feature_list:   # apply in order
    target[param_index] = value
```

**Previous state:** Randomly sampled from any preset.

**Templates (8):**
```
"{feature_1} and {feature_2}"
"{feature_1} with {feature_2}"
"{feature_1} but also {feature_2}"
"both {feature_1} and {feature_2}"
"{feature_1} plus {feature_2}"
"{feature_1} while also {feature_2}"
"{feature_1} together with {feature_2}"
"{feature_1} and at the same time {feature_2}"
```

---

### Category J — Blend Two Emotions (7%)

Two named emotions combined with a conjunction or weighting phrase.

**Examples:**
```
"happy but a little sad"
"excited and scared"
"mostly happy with a bit of confusion"
"half sad half surprised"
"slightly angry but also confused"
"sad with some anger"
"a mix of loving and playful"
```

**Blend weights:**
```python
# "mostly X with a bit of Y"  → 0.75 / 0.25
# "half X half Y"              → 0.50 / 0.50
# "X but slightly Y"           → 0.70 / 0.30
# "X and Y"                    → 0.55 / 0.45  (first emotion slightly dominant)
# "X mixed with Y"             → 0.50 / 0.50
```

**Target computation:**
```python
target[i] = weight_a * preset_a[i] + weight_b * preset_b[i]
# clip to valid range
```

**Previous state:** Randomly sampled from any preset.

**Templates (8):**
```
"{emotion_a} but also {emotion_b}"
"{emotion_a} and {emotion_b} at the same time"
"mostly {emotion_a} with a bit of {emotion_b}"
"half {emotion_a} half {emotion_b}"
"{emotion_a} mixed with {emotion_b}"
"between {emotion_a} and {emotion_b}"
"{emotion_a} but slightly {emotion_b}"
"a mix of {emotion_a} and {emotion_b}"
```

---

### Category K — Narrative / Scenario Context (5%)

Natural language description of a situation that implies an emotion.
No emotion word is named directly — the emotion is inferred.

**Examples:**
```
"the dog just got a treat"
"someone is at the door"
"it's nap time"
"the dog sees a squirrel"
"thunder just happened"
"the dog lost its toy"
"getting belly rubs"
"the vet just walked in"
"playing fetch"
"owner just came home"
"just woke up"
"meeting a new dog"
```

**Scenario → Implied Emotion:**
```python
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
```

**Target computation:**
```python
target = PRESETS[SCENARIO_MAP[keyword]]
# Add small noise same as Category A
```

**Previous state:** Randomly sampled from any preset.

**Templates (6):**
```
"the dog just {scenario_event}"
"imagine the dog {scenario_situation}"
"{scenario_event} reaction"
"the dog is {scenario_situation_ing}"
"{scenario_trigger} just happened"
"what if the dog {scenario_situation}"
```

---

### Category L — Reset / Undo / Neutral (3%)

Commands that reset the dog to neutral state.

**Examples:**
```
"reset"
"go back to normal"
"neutral"
"default"
"undo that"
"reset everything"
"back to neutral"
"calm down"
"return to normal"
"start over"
```

**Target computation:**
```python
target = PRESETS["neutral"]
# No noise for "reset"/"neutral" commands
# Tiny noise (±0.03) for "calm down" variant only
```

**Previous state:** Can be any state including extremes.
Reset must always converge to neutral regardless of starting point.

**Templates (6):**
```
"reset"
"go back to normal"
"neutral"
"default"
"undo that"
"reset everything"
```

---

### Category M — Hold / Preserve Partial State (4%)

Changes some features while explicitly keeping others the same.
Only the named changed feature(s) are updated; held features inherit exactly.

**Examples:**
```
"keep the tail wagging but stop blushing"
"same expression but open the eyes"
"keep smiling but droop the ears"
"everything the same but add more blush"
"maintain the head tilt but relax the eyebrows"
```

**Target computation:**
```python
target = list(previous_state)   # start from previous
# Apply changes only to named changed params
# Held params remain exactly as previous_state
```

**Previous state:** MUST have something non-neutral to preserve.
The "keep" clause is meaningless from neutral.

**Templates (6):**
```
"keep {feature_1} but change {feature_2}"
"same {feature_1} but {action} the {feature_2}"
"maintain {feature_1} while {verb_ing} {feature_2}"
"everything the same but {action} the {feature_2}"
"keep the {body_part_1} but {verb} the {body_part_2}"
"{feature_1} stays the same, {action} {feature_2}"
```

---

### Category N — Tilt / Direction Only (3%)

Commands that only address head orientation.
All other params carry forward from previous_state.

**Examples:**
```
"tilt left"
"tilt right"
"lean to the right"
"head tilt"
"tilt the head a little"
"tilt slightly right"
"straighten the head"
"no tilt"
```

**Tilt values:**
```python
TILT_VALUES = {
    "tilt left":          -0.5,
    "tilt right":          0.5,
    "tilt slightly left": -0.2,
    "tilt slightly right": 0.2,
    "head tilt":           0.45,   # slight right bias (canonical dog head tilt)
    "no tilt":             0.0,
    "straighten":          0.0,
    "lean left":          -0.4,
    "lean right":          0.4,
}
```

**Target computation:**
```python
target = list(previous_state)
target[8] = TILT_VALUES[phrase]   # index 8 = tilt
```

**Previous state:** Randomly sampled from any preset.

**Templates (6):**
```
"tilt {direction}"
"lean {direction}"
"head tilt {direction}"
"tilt the head {intensity} {direction}"
"turn the head {direction}"
"look {direction}"
```

---

### Category O — Affectionate / Human Address (4%)

Conversational commands phrased as talking to the dog.
After stripping pleasantries, delegates to the underlying category.

**Examples:**
```
"look happy for me"
"show me your excited face"
"give me a smile"
"let me see sad eyes"
"can you wag your tail"
"be a happy puppy"
"show me how scared you are"
"do your confused face"
```

**Target computation:**
Delegate to underlying category after parsing:
- "look happy for me" → Category A (happy)
- "give me a smile" → Category D (smile)
- "show me how scared you are" → Category A (scared)

**Previous state:** Same as the delegated underlying category.

**Templates (8):**
```
"look {emotion} for me"
"show me your {emotion} face"
"give me a {feature_action}"
"let me see {emotion} eyes"
"can you {feature_action}"
"be a {emotion} puppy"
"show me how {emotion} you are"
"do your {emotion} face"
```

---

## Distribution

Total: **20,000 samples**

| Category | Label | Count | % |
|---|---|---|---|
| A — Pure Preset | pure_preset | 2800 | 14% |
| B — Intensity Preset | intensity_preset | 2400 | 12% |
| C — Extended Emotion | extended_emotion | 1000 | 5% |
| D — Single Feature | single_feature | 1800 | 9% |
| E — Feature + Intensity | feature_intensity | 1400 | 7% |
| F — Direct Value | direct_value | 1000 | 5% |
| G — Relative Delta | relative_delta | 1800 | 9% |
| H — Negation | negation | 1200 | 6% |
| I — Multi-Feature | multi_feature | 1400 | 7% |
| J — Blend Emotions | blend_emotion | 1400 | 7% |
| K — Narrative | narrative | 1000 | 5% |
| L — Reset | reset | 600 | 3% |
| M — Hold Partial | hold_partial | 800 | 4% |
| N — Tilt Only | tilt_only | 600 | 3% |
| O — Affectionate | affectionate | 800 | 4% |
| **Total** | | **20,000** | 100% |

**Split:** 80% train / 10% val / 10% test, stratified by category.

```
train.json  → 16,000
val.json    →  2,000
test.json   →  2,000
```

---

## previous_state Sampling Policy

```python
def sample_previous_state(mode="any"):
    if mode == "any":
        base = random.choice(list(PRESETS.values()))
    elif mode == "non_neutral":
        base = random.choice([v for k,v in PRESETS.items() if k != "neutral"])
    elif mode == "neutral":
        base = PRESETS["neutral"]
    # Jitter: uniform(-0.06, 0.06) per param, clip to range
    return [clip(b + uniform(-0.06, 0.06), lo, hi) for b,(lo,hi) in zip(base, PARAM_RANGES)]
```

| Category | Mode |
|---|---|
| A, B, C, I, J, K, O | any |
| D, E, F, N | any |
| G | non_neutral |
| H | non_neutral (with target feature active) |
| L | any (including extremes) |
| M | non_neutral |

---

## Edge Cases

| # | Case | Resolution |
|---|---|---|
| EC-1 | Conflicting compound ("happy but angry") | Weighted blend 0.55/0.45 toward first emotion |
| EC-2 | Delta pushes out of range | Clip to range; generate boundary samples intentionally (10% of Cat G) |
| EC-3 | Unknown emotion not in any map | Fall back to neutral + small noise |
| EC-4 | "eyes" ambiguous (eyelid vs pupil) | "open/close" → eyelid; "big/small" → both eyelid + pupil |
| EC-5 | "head tilt" with no direction | Default to 0.45 (right, canonical dog tilt) |
| EC-6 | Negation of already-zero feature | Keep sample; limit to 15% of Category H |
| EC-7 | Sentence too long (>25 tokens after preprocess) | Reject; keep templates short |
| EC-8 | Near-duplicate sentences | Remove pairs with Levenshtein similarity > 0.92 |
| EC-9 | Same command as current state | Generate as no-op samples — 5% of Category A, target ≈ previous_state |
| EC-10 | Numeric magnitude commands ("set tail to 0.7") | Out of scope — exclude |

---

## Data Quality Rules

### Hard Rules (reject sample if violated)
```
R1:  target_params must be exactly 9 floats
R2:  mouth, eyebrow, ear, tilt must be in [-1.0, 1.0]
R3:  eyelid, pupil, tail, tongue, blush must be in [0.0, 1.0]
R4:  All values rounded to 4 decimal places
R5:  previous_state must satisfy same range constraints
R6:  input_text must be non-empty after stripping whitespace
R7:  input_text must be at most 120 characters
R8:  category label must be one of the 15 defined category IDs
R9:  No duplicate (input_text, previous_state_hash) pairs
```

### Soft Rules (flag but keep)
```
R10: No single emotion > 15% within Category A
R11: No single body part > 25% within Category D
R12: At least 40% of Category G must have |target[i] - previous[i]| > 0.1
R13: Category L targets must be within 0.05 of PRESETS["neutral"]
R14: Category J blend weights must sum to 1.0
R15: After preprocessing, token sequence must be >= 1 token
R16: All template placeholders must be filled before emitting
R17: All synonyms from synonym_map.json must appear at least once
R18: At least 30% of samples per category must use a synonym/paraphrase
R19: No intensity token may appear in > 30% of Category B or E samples
```

---

## Output Schema per Sample

```json
{
  "id": "uuid4-string",
  "category": "pure_preset",
  "input_text": "make the dog very happy",
  "target_params": [0.923, 0.34, 0.075, 0.68, 0.26, 1.0, 0.9, 0.55, 0.175],
  "previous_state": [-0.7, 0.68, 0.35, 0.72, 0.81, 0.0, 0.0, 0.0, -0.2],
  "metadata": {
    "emotion": "happy",
    "intensity": "very",
    "template_id": "B_02",
    "resolution": null,
    "edge_case": null,
    "trivial_negation": false
  }
}
```

---

## Implementation Files

| File | Purpose | Status |
|---|---|---|
| `data/dataset_generator.py` | Main generator — all 15 categories | ✅ Built |
| `data/generated/train.json` | 16,000 samples | ✅ Generated |
| `data/generated/val.json` | 2,000 samples | ✅ Generated |
| `data/generated/test.json` | 2,000 samples | ✅ Generated |
| `data/generated/categories/pure_preset.json` | 2,800 samples | ✅ |
| `data/generated/categories/intensity_preset.json` | 2,400 samples | ✅ |
| `data/generated/categories/extended_emotion.json` | 1,000 samples | ✅ |
| `data/generated/categories/single_feature.json` | 1,800 samples | ✅ |
| `data/generated/categories/feature_intensity.json` | 1,400 samples | ✅ |
| `data/generated/categories/direct_value.json` | 1,000 samples | ✅ |
| `data/generated/categories/relative_delta.json` | 1,800 samples | ✅ |
| `data/generated/categories/negation.json` | 1,200 samples | ✅ |
| `data/generated/categories/multi_feature.json` | 1,400 samples | ✅ |
| `data/generated/categories/blend_emotion.json` | 1,400 samples | ✅ |
| `data/generated/categories/narrative.json` | 1,000 samples | ✅ |
| `data/generated/categories/reset.json` | 600 samples | ✅ |
| `data/generated/categories/hold_partial.json` | 800 samples | ✅ |
| `data/generated/categories/tilt_only.json` | 600 samples | ✅ |
| `data/generated/categories/affectionate.json` | 800 samples | ✅ |

## Generation Summary

| Split | Count | % |
|---|---|---|
| train.json | 16,000 | 80% |
| val.json | 2,000 | 10% |
| test.json | 2,000 | 10% |
| **Total** | **20,000** | 100% |

Generated with `random.seed(42)` for reproducibility.
Run: `venv/bin/python -m data.dataset_generator`

**Dependencies:**
- `preprocessor/synonym_map.json` — synonym coverage for R17/R18
- `preprocessor/preprocessor.py` — validate R15 (no empty token output)
- `model/regression_head.py` — PARAM_NAMES, ZERO_ONE_PARAMS, ranges
- `tokenizer/hybrid_tokenizer.py` — max_seq_len=32 for R7/EC-7
