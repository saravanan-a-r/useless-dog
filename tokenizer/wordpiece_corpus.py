"""
Generates a synthetic word corpus for training the WordPiece tokenizer.

Takes all words from vocab.json and expands them with common English inflections
so WordPiece learns useful subword units like ##ing, ##ed, ##ly, ##er, ##ness etc.
"""

import json
import os


# Inflection rules: (suffix_to_check, transformation) → new word
# Each base word is tried against every rule.

def _apply_inflections(word: str) -> list[str]:
    """Return all inflected forms of a given base word."""
    forms = [word]

    # --- Verbs (actions): wag, smile, tilt, droop, blink ...
    # +ing
    if word.endswith("e") and len(word) > 2:
        forms.append(word[:-1] + "ing")       # smile → smiling
    elif len(word) >= 3 and word[-1] == word[-2]:  # wag → wagging (double consonant)
        forms.append(word + word[-1] + "ing")
    else:
        forms.append(word + "ing")             # tilt → tilting

    # +ed
    if word.endswith("e"):
        forms.append(word + "d")               # smile → smiled
    elif len(word) >= 3 and word[-1] == word[-2]:
        forms.append(word + word[-1] + "ed")   # wag → wagged
    else:
        forms.append(word + "ed")              # tilt → tilted

    # +er (comparative / agent noun)
    if word.endswith("e"):
        forms.append(word + "r")               # smile → smiler
    else:
        forms.append(word + "er")              # wag → wagger, tilt → tilter

    # +s / +es
    if word.endswith(("s", "sh", "ch", "x", "z")):
        forms.append(word + "es")
    else:
        forms.append(word + "s")

    # --- Adjectives / emotions: happy, angry, sad, calm ...
    # +ly (adverb)
    if word.endswith("y"):
        forms.append(word[:-1] + "ily")        # happy → happily, angry → angrily
    elif word.endswith("le"):
        forms.append(word[:-2] + "ly")         # gentle → gently
    else:
        forms.append(word + "ly")              # calm → calmly, soft → softly

    # +ness
    if word.endswith("y"):
        forms.append(word[:-1] + "iness")      # happy → happiness
    else:
        forms.append(word + "ness")            # sad → sadness, calm → calmness

    # comparative / superlative
    if word.endswith("y"):
        forms.append(word[:-1] + "ier")        # happy → happier, angry → angrier
        forms.append(word[:-1] + "iest")       # happy → happiest
    elif word.endswith("e"):
        forms.append(word + "r")               # wide → wider
        forms.append(word + "st")              # wide → widest
    else:
        forms.append(word + "er")              # slow → slower, fast → faster
        forms.append(word + "est")             # slow → slowest

    # +ful / +less / +ish
    forms.append(word + "ful")                 # playful, joyful
    forms.append(word + "less")                # hopeless, restless
    forms.append(word + "ish")                 # reddish, sluggish

    # un+ prefix
    forms.append("un" + word)                  # unhappy, unafraid

    # de+ prefix
    forms.append("de" + word)                  # decrease

    # re+ prefix
    forms.append("re" + word)                  # relax → rerelax (noise is ok, WordPiece handles it)

    return list(set(forms))  # deduplicate


def generate_corpus(vocab_path: str, output_path: str) -> list[str]:
    """
    Load vocab.json, expand every word with inflections,
    save the corpus as a plain text file (one word per line).
    Returns the full list of words.
    """
    with open(vocab_path, "r") as f:
        vocab = json.load(f)

    # Skip special tokens like [PAD], [UNK] etc.
    base_words = [w for w in vocab.keys() if not (w.startswith("[") and w.endswith("]"))]

    # Additional domain-specific words not in vocab but likely to appear as OOV
    extra_words = [
        # emotion variants
        "dejected", "dopey", "woozy", "elated", "mellow", "sombre", "somber",
        "thrilled", "pumped", "hyper", "drowsy", "exhausted", "shocked",
        "startling", "frightened", "terrifying", "horrified", "delighted",
        "overjoyed", "miserable", "gloomy", "glum", "perky", "peppy",
        "lively", "sluggish", "dazed", "dazzled", "flustered", "flushed",
        "sheepish", "forlorn", "wretched", "blissful", "serene", "agitated",
        "restless", "uneasy", "woeful", "distressed", "distraught",
        # action variants
        "wagging", "smiling", "frowning", "drooping", "tilting", "perking",
        "blinking", "squinting", "panting", "blushing", "widening", "narrowing",
        "raising", "lowering", "sticking", "hiding", "shaking", "wiggling",
        "nodding", "hanging", "lifting", "dropping", "scrunching", "furrowing",
        "curling", "spreading", "pressing", "dimming", "brightening",
        "dilating", "constricting", "twitching", "relaxing", "tensing",
        "pulling", "pushing", "resetting", "stopping", "starting",
        # adverb / adjective forms
        "happily", "sadly", "angrily", "excitedly", "sleepily", "nervously",
        "calmly", "proudly", "shyly", "lovingly", "playfully", "gently",
        "aggressively", "slightly", "partially", "completely", "deeply",
        "heavily", "lightly", "moderately", "extremely", "barely",
        # intensified / comparative
        "happier", "sadder", "angrier", "calmer", "sleepier", "prouder",
        "happiest", "saddest", "angriest", "calmest", "sleepiest",
        # compound / misc
        "halfopen", "halfclosed", "wideeyed", "droopyeared", "wagtail",
        "flabbergasted", "discombobulated", "overwhelmed", "underwhelmed",
    ]

    all_words = base_words + extra_words
    corpus = []
    for word in all_words:
        corpus.extend(_apply_inflections(word))

    # Deduplicate and sort
    corpus = sorted(set(corpus))

    with open(output_path, "w") as f:
        for word in corpus:
            f.write(word + "\n")

    print(f"Corpus: {len(corpus)} words saved to {output_path}")
    return corpus


if __name__ == "__main__":
    base = os.path.dirname(__file__)
    generate_corpus(
        vocab_path=os.path.join(base, "vocab.json"),
        output_path=os.path.join(base, "wordpiece_corpus.txt"),
    )
