"""
rule_based_detector.py
----------------------
STEP 3 (a) of the pipeline: Rule-Based / Dictionary-Based detection.

A simple baseline that needs no training:
    Rule 1 (script check): mostly Urdu-script letters -> Urdu,
                           mostly Latin (A-Z) letters  -> English
    Rule 2 (dictionary)  : for mixed-script text, count known English vs
                           Urdu stopwords; whichever list matches more wins.

We compare this baseline with the machine learning models later.
"""

from language_resources import (
    ARABIC_SCRIPT_PATTERN,
    LATIN_SCRIPT_PATTERN,
    URDU_STOPWORDS,
)
from preprocessing import ENGLISH_STOPWORDS, clean_text

URDU_SCRIPT_THRESHOLD = 0.5  # more than half of the letters are Urdu script

# Text with a script ratio between these two values is "mixed" (e.g. an Urdu
# sentence with many English words), so the script alone is not trusted.
MIXED_SCRIPT_LOWER = 0.3
MIXED_SCRIPT_UPPER = 0.7


def urdu_script_ratio(text):
    """Return the fraction of letters in the text that are Urdu (Arabic) script.

    The text is cleaned first, so digits, punctuation and links are not counted.
    Returns None if the text has no English or Urdu letters at all.
    """
    cleaned_text = clean_text(text)
    urdu_letters = len(ARABIC_SCRIPT_PATTERN.findall(cleaned_text))
    latin_letters = len(LATIN_SCRIPT_PATTERN.findall(cleaned_text))
    total_letters = urdu_letters + latin_letters
    if total_letters == 0:
        return None  # only numbers, emojis, links or another script
    return urdu_letters / total_letters


def detect_language_rule_based(text):
    """Detect the language of a text using rules only.

    Returns a tuple: (predicted_label, short_explanation)
    """
    script_ratio = urdu_script_ratio(text)

    # Rule 0: nothing to analyse
    if script_ratio is None:
        return "Unknown", "no English or Urdu letters found"

    # Rule 1: script check (clear cases)
    if script_ratio >= MIXED_SCRIPT_UPPER:
        return "Urdu", f"{script_ratio:.0%} of letters are Urdu script"
    if script_ratio <= MIXED_SCRIPT_LOWER:
        return "English", f"{1 - script_ratio:.0%} of letters are English (A-Z)"

    # Rule 2: dictionary lookup for mixed-script text
    tokens = clean_text(text).split()
    english_hits = sum(token in ENGLISH_STOPWORDS for token in tokens)
    urdu_hits = sum(token in URDU_STOPWORDS for token in tokens)
    explanation = (
        f"mixed script, English stopwords: {english_hits}, Urdu stopwords: {urdu_hits}"
    )

    if urdu_hits > english_hits:
        return "Urdu", explanation
    if english_hits > urdu_hits:
        return "English", explanation
    # Tie: fall back to whichever script is in the majority
    if script_ratio > URDU_SCRIPT_THRESHOLD:
        return "Urdu", explanation
    return "English", explanation
