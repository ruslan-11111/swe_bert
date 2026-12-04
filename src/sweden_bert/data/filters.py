"""Step 3: text normalization, quality filtering, and exact deduplication."""

import re
from collections.abc import Iterable

from sweden_bert.data.dataset import CleanText, Pair
from sweden_bert.data.text import normalize

MIN_WORDS, MAX_WORDS = 4, 35
BAD_CHARS = re.compile(r"[_@#|<>{}\[\]=*~^\\]|https?://|www\.")
PAIRS = (("(", ")"), ("[", "]"))


def is_clean_text(text: str) -> bool:
    """Keep only well-formed prose as defined by proper length, capitalization, proper chars."""
    words = text.split()
    if not MIN_WORDS <= len(words) <= MAX_WORDS:
        return False
    if not (text[0].isupper() and text[-1] in ".?!"):
        return False
    if BAD_CHARS.search(text):
        return False
    return True


def filter_texts(texts: Iterable[CleanText]) -> list[CleanText]:
    """Keep the first well-formed occurrence of each text in source order."""
    seen = set()
    kept = []
    for record in texts:
        text = normalize(record.text)
        key = text.lower()
        if key not in seen and is_clean_text(text):
            seen.add(key)
            kept.append(CleanText(text, record.source))
    return kept


def filter_pairs(pairs: Iterable[Pair]) -> list[Pair]:
    return [pair for pair in pairs if is_clean_text(pair.correct)]
