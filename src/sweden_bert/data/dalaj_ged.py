import json
import logging
import re
import zipfile
from collections import Counter
from functools import cached_property
from pathlib import Path

from sweden_bert.data.dataset import CleanText, Dataset, Pair
from sweden_bert.data.download import download_remote_file
from sweden_bert.data.text import normalize

log = logging.getLogger(__name__)

DALAJ_URL = (
    "https://svn.spraakbanken.gu.se/sb-arkiv/pub/dalaj/dalaj-ged-superlim/dalaj-ged-superlim.zip"
)
DALAJ_FILENAME = "dalaj-ged-superlim.zip"


LEARNER_SOURCE = "Dalaj.v.2 -- SweLL gold"
TEXTBOOK_SOURCE = "COCTAILL lesson text"
SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,!?;:)])")


class DaLAJGEDDataset(Dataset):
    name = "dalaj"

    @property
    def path(self) -> Path:
        return self.artifacts_raw_dir / DALAJ_FILENAME

    def download(self) -> None:
        download_remote_file(DALAJ_URL, DALAJ_FILENAME, self.artifacts_raw_dir)

    @cached_property
    def rows(self) -> list[dict]:
        """Return raw rows with their original split (train, dev, or test)."""
        rows = []
        with zipfile.ZipFile(self.path) as archive:
            for member_name in sorted(archive.namelist()):
                if not member_name.endswith(".jsonl"):
                    continue

                split = member_name.rsplit("_", 1)[1].removesuffix(".jsonl")
                lines = archive.read(member_name).decode("utf-8").splitlines()
                rows.extend({**json.loads(line), "split": split} for line in lines)
        return rows

    def clean_texts(self) -> list[CleanText]:
        return [
            CleanText(text=row["sentence"], source="coctaill")
            for row in self.rows
            if row["meta"]["data_source"] == TEXTBOOK_SOURCE and row["label"] == "correct"
        ]

    def pairs(self) -> list[Pair]:
        pairs = []
        dropped = Counter()

        for row_index, row in enumerate(self.rows):
            if row["label"] != "incorrect" or row["meta"]["data_source"] != LEARNER_SOURCE:
                continue

            labels = self._error_labels(row)

            # Drop punctuation-only errors
            if labels & {"P"}:
                dropped["punctuation"] += 1
            elif (correct := self._rebuild_correct(row)) is None:
                dropped["bad_rebuild"] += 1
            else:
                error_label = "+".join(sorted(labels)) or "unlabelled"
                pairs.append(
                    Pair(
                        pair_id=f"dalaj-{row['split']}-{row_index}",
                        correct=correct,
                        incorrect=normalize(row["sentence"]),
                        errors=(f"dalaj:{error_label}",),
                        source=self.name,
                    )
                )

        log.info(f"Processed {len(pairs)} DaLAJ pairs (dropped: {dict(dropped)}).")
        return pairs

    def _error_labels(self, row: dict) -> set[str]:
        labels = row["meta"]["error_label"].split(",")
        return {label for label in map(str.strip, labels) if label}

    def _rebuild_correct(self, row: dict) -> str | None:
        """Apply the annotated correction, or return None if it cannot be applied cleanly."""
        sentence, meta = row["sentence"], row["meta"]
        span = meta["error_span"]
        confusion_pair = meta["confusion_pair"]
        start, stop = span["start"], span["stop"]
        incorrect_span = confusion_pair["incorrect_span"]
        correction = confusion_pair["correction"]

        if start is None or stop is None or correction is None:
            return None

        start, stop = int(start), int(stop)
        if sentence[start:stop] != (incorrect_span or ""):
            # offsets don't point at the annotated span
            return None

        if start == stop:
            # Keep an inserted word separate from its neighbours.
            correction = f" {correction} "

        edited = sentence[:start] + correction + sentence[stop:]
        corrected_sentence = normalize(SPACE_BEFORE_PUNCT.sub(r"\1", edited))

        # Every word of the result must come from the sentence or the correction.
        # Otherwise the edit glued or split words (e.g. "olika" + "islamiska" -> "olikaislamiska").
        allowed_words = {
            self._strip_punctuation(word) for word in sentence.split() + correction.split()
        }
        if any(
            self._strip_punctuation(word) not in allowed_words
            for word in corrected_sentence.split()
        ):
            return None
        if corrected_sentence == normalize(sentence):
            return None
        return corrected_sentence

    def _strip_punctuation(self, word: str) -> str:
        return word.strip(".,!?;:\"'()")
