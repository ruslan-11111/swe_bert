"""Dataset interface and record types for training data sources."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from sweden_bert.config import RAW_DIR


def score_for(n_errors: int) -> float:
    """Target score for a text with a given number of errors.

    The per-error contribution is the mean computed from the provided starter data
    (artifacts/inputs/orig_train.jsonl).

    Args:
        n_errors: Number of errors in the text.

    Returns:
        0.95 for a correct text, otherwise a lower score, at least 0.05.
    """
    if n_errors == 0:
        return 0.95

    return round(max(0.05, 0.55 - 0.15 * n_errors), 2)


@dataclass(frozen=True)
class CleanText:
    """Correct text for later automated corruption."""

    text: str
    source: str


@dataclass(frozen=True)
class Pair:
    """A correct text paired with a variant that differs only by errors."""

    pair_id: str
    correct: str
    incorrect: str
    errors: tuple[str, ...]
    source: str
    n_errors: int | None = None

    def examples(self) -> tuple[dict, dict]:
        """Expand a pair into the reference training format, correct example first."""
        n_errors = len(self.errors) if self.n_errors is None else self.n_errors
        return (
            self._example(self.correct, (), 0),
            self._example(self.incorrect, self.errors, n_errors),
        )

    def _example(self, text: str, errors: tuple[str, ...], n_errors: int) -> dict:
        return {
            "text": text,
            "score": score_for(n_errors),
            "label": "good" if n_errors == 0 else "poor",
            "n_errors": n_errors,
            "errors": list(errors),
            "source": self.source,
            "pair_id": self.pair_id,
        }


class Dataset(ABC):
    """A raw source that provides clean texts, pairs, or both."""

    name: ClassVar[str]

    def __init__(self) -> None:
        self.artifacts_raw_dir = RAW_DIR

    @abstractmethod
    def download(self) -> None:
        """Ensure the raw files are available locally."""
        raise NotImplementedError

    def clean_texts(self) -> list[CleanText]:
        """Return the source's clean texts, if any.

        Example:
            [CleanText(text="Hon läser en bok.", source="coctaill")]
        """
        return []

    def pairs(self) -> list[Pair]:
        """Return the source's pairs of a correct text and its incorrect variant, if any.

        Each pair also lists the errors in the incorrect variant.

        Example:
            [
                Pair(
                    pair_id="example-1",
                    correct="Hon läser en bok.",
                    incorrect="Hon läsa en bok.",
                    errors=("verb_form",),
                    source="example",
                )
            ]
        """
        return []
