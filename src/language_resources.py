"""
language_resources.py
---------------------
Hand-made word lists and character ranges used by the project.

NLTK ships an English stopword list, but it has NO list for Urdu,
so we wrote the Urdu list ourselves from common function words.
"""

import re

# ---------------------------------------------------------------------------
# Unicode ranges
# ---------------------------------------------------------------------------
# Urdu is written in the Perso-Arabic script. These Unicode blocks cover
# Arabic, Arabic Supplement and the Arabic Presentation Forms.
ARABIC_SCRIPT_PATTERN = re.compile(
    r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]"
)

# English uses the basic Latin alphabet (A-Z).
LATIN_SCRIPT_PATTERN = re.compile(r"[A-Za-z]")

# ---------------------------------------------------------------------------
# Urdu stopwords (Urdu script)
# ---------------------------------------------------------------------------
URDU_STOPWORDS = {
    "ہے", "ہیں", "ہو", "ہوں", "ہوا", "ہوئی", "ہوئے", "تھا", "تھی", "تھے",
    "کا", "کی", "کے", "کو", "میں", "سے", "نے", "پر", "تک", "اور", "یا",
    "یہ", "وہ", "اس", "ان", "جو", "جس", "جن", "کہ", "تو", "بھی", "ہی",
    "نہ", "نہیں", "ایک", "کر", "کیا", "کیے", "کرنا", "کرتے", "کرتا", "کرتی",
    "گیا", "گئی", "گئے", "رہا", "رہی", "رہے", "لیے", "لئے", "اپنا", "اپنی",
    "اپنے", "کچھ", "سب", "بہت", "ہم", "آپ", "تم", "مجھے", "ہمیں", "انہوں",
    "جب", "اب", "پھر", "لیکن", "مگر", "اگر", "بعد", "پہلے", "ساتھ", "والے",
    "والا", "والی", "سکتا", "سکتی", "سکتے", "چاہیے", "دیا", "دی", "دیے",
}
