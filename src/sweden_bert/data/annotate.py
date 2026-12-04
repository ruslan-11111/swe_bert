"""Annotate clean Swedish texts with Stanza."""

import logging
from dataclasses import asdict
from pathlib import Path

from sweden_bert.data.dataset import CleanText
from sweden_bert.data.jsonl import write_jsonl

log = logging.getLogger(__name__)
PROCESSORS = "tokenize,pos,lemma,depparse"
CHUNK_SIZE = 2000


def _word_dict(word) -> dict:
    token = word.parent
    return {
        "id": word.id,
        "text": word.text,
        "lemma": word.lemma or word.text,
        "upos": word.upos,
        "feats": (
            dict(feature.split("=", 1) for feature in word.feats.split("|")) if word.feats else {}
        ),
        "head": word.head,
        "deprel": word.deprel,
        "start": token.start_char,
        "end": token.end_char,
    }


def annotate(texts: list[CleanText], output: Path, model_dir: Path) -> None:
    import stanza
    import torch

    parser = stanza.Pipeline(
        "sv",
        dir=str(model_dir),
        processors=PROCESSORS,
        use_gpu=torch.cuda.is_available(),
        # Reuse installed model files and fetch missing ones.
        download_method=stanza.DownloadMethod.REUSE_RESOURCES,
        verbose=False,
    )

    def records():
        for start in range(0, len(texts), CHUNK_SIZE):
            chunk = texts[start : start + CHUNK_SIZE]
            documents = parser.bulk_process([record.text for record in chunk])
            for record, doc in zip(chunk, documents, strict=True):
                sentences = [
                    [_word_dict(word) for word in sentence.words] for sentence in doc.sentences
                ]
                yield {**asdict(record), "sentences": sentences}
            log.info(f"Annotated {start + len(chunk)} / {len(texts)} texts")

    write_jsonl(output, records())
