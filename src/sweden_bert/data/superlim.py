"""Clean Swedish text from SweFAQ, SweWiC, and SweWinograd in SuperLim 2."""

import logging
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from pyarrow.parquet import read_table
from sweden_bert.data.dataset import CleanText, Dataset
from sweden_bert.data.filters import MAX_WORDS

log = logging.getLogger(__name__)

SUPERLIM_REPO = "sprakbanken-se/superlim-2"
SUPERLIM_REVISION = "e70516a7f2397b68e4f2bef3cb984944b1c670eb"
SUPERLIM_CONFIGS = ("swewic", "swefaq", "swewinograd")
SUPERLIM_SPLITS = ("train", "dev", "test")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ])")


def split_passages(paragraph: str) -> Iterator[str]:
    """Split on sentence boundaries and greedily join adjacent short sentences."""
    sentences = [part.strip() for part in SENTENCE_END.split(paragraph) if part.strip()]
    index = 0
    while index < len(sentences):
        passage = sentences[index]
        index += 1
        if index < len(sentences):
            combined = f"{passage} {sentences[index]}"
            if len(combined.split()) <= MAX_WORDS:
                passage = combined
                index += 1
        yield passage


class SuperLimDataset(Dataset):
    name = "superlim"

    def download(self) -> None:
        download_superlim(self.artifacts_raw_dir / self.name)

    def clean_texts(self) -> list[CleanText]:
        return [
            CleanText(text=text, source=subset)
            for subset in SUPERLIM_CONFIGS
            for text in self._texts(subset)
        ]

    def _texts(self, subset: str) -> Iterator[str]:
        raw_dir = self.artifacts_raw_dir / self.name
        rows = [
            row
            for split in SUPERLIM_SPLITS
            for row in read_table(superlim_path(raw_dir, subset, split)).to_pylist()
        ]
        if subset == "swefaq":
            yield from (row["question"] for row in rows)
            answers = {answer for row in rows for answer in row["candidate_answers"]}
            for answer in sorted(answers):
                yield from split_passages(answer)
        elif subset == "swewic":
            for row in rows:
                yield row["first"]["context"]
                yield row["second"]["context"]
        elif subset == "swewinograd":
            yield from (row["text"] for row in rows)
        else:
            raise ValueError(f"Unsupported SuperLim subset: {subset}")


def superlim_path(dest_dir: Path, config: str, split: str) -> Path:
    return dest_dir / f"{config}_{split}.parquet"


def download_superlim(dest_dir: Path) -> list[Path]:
    paths = []

    for repo in SUPERLIM_CONFIGS:
        for split in SUPERLIM_SPLITS:
            dest = superlim_path(dest_dir, repo, split)
            if dest.exists():
                log.info(f"{dest.name} already downloaded")
            else:
                cached = hf_hub_download(
                    SUPERLIM_REPO,
                    f"{repo}/{split}-00000-of-00001.parquet",
                    repo_type="dataset",
                    revision=SUPERLIM_REVISION,
                )
                dest_dir.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=dest_dir) as staging_dir:
                    partial = Path(staging_dir) / dest.name
                    shutil.copyfile(cached, partial)
                    partial.replace(dest)
                log.info(f"downloaded {dest.name}")
            paths.append(dest)
    return paths
