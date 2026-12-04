"""Create seeded rule-based pairs from cached parser annotations."""

import random
from dataclasses import asdict
from pathlib import Path

from sweden_bert.config import CONFIG
from sweden_bert.data.corrupt import corrupt
from sweden_bert.data.dataset import CleanText, Pair
from sweden_bert.data.jsonl import read_jsonl
from sweden_bert.data.lexicon import Lexicon
from sweden_bert.data.tokens import from_annotation, render

ERRORS_PER_TEXT_PROBS = {1: 0.6, 2: 0.3, 3: 0.1}


def synthetic_pairs(texts: list[CleanText], annotations: Path, lexicon: Lexicon) -> list[Pair]:
    rows = list(read_jsonl(annotations))
    for index, (text, row) in enumerate(zip(texts, rows, strict=True)):
        if asdict(text) != {"text": row["text"], "source": row["source"]}:
            raise ValueError(f"Annotation cache does not match clean text at row {index}")

    rng = random.Random(CONFIG.seed)
    pairs = []
    for index, (text, row) in enumerate(zip(texts, rows, strict=True)):
        sentences = from_annotation(text.text, row["sentences"])
        count = rng.choices(
            list(ERRORS_PER_TEXT_PROBS), weights=list(ERRORS_PER_TEXT_PROBS.values())
        )[0]
        errors = corrupt(sentences, count, lexicon, rng)
        incorrect = render(sentences)
        if errors and incorrect != text.text:
            pairs.append(
                Pair(f"{text.source}-{index}", text.text, incorrect, tuple(errors), text.source)
            )
    return pairs
