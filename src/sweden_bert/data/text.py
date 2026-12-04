"""Text normalization shared by all sources."""

import unicodedata


def normalize(text: str) -> str:
    """NFC + collapsed whitespace."""
    return " ".join(unicodedata.normalize("NFC", text).split())
