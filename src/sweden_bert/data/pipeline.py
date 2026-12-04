"""Prepare Swedish grammaticality datasets in seven stages.

1. Read the original starter training file. Download missing DaLAJ, SuperLim 2,
   and SALDO corpora to artifacts/raw.
2. Reconstruct DaLAJ learner pairs by correcting the annotated error. Collect
   clean texts from COCTAILL and SuperLim's SweWiC, SweFAQ, and SweWinograd
   subsets. Write 02_pairs.jsonl, 02_dalaj_pairs.jsonl, and
   02_clean_texts.jsonl under artifacts/interim.
3. Normalize, quality-filter, and deduplicate clean texts. Drop malformed DaLAJ
   pairs. Write 03_dalaj_pairs.jsonl and 03_clean_texts.jsonl under
   artifacts/interim.
4. Generate artifacts/interim/04_annotated.jsonl (if missing) with Swedish
   Stanza. Stanza stores its model files and resources.json under
   artifacts/stanza.
5. Check that the annotations match the filtered texts. Use them with SALDO
   inflections and try grammar rules in seeded random order to write
   artifacts/interim/05_synthetic_pairs.jsonl.
6. Use LLM to generate 1000 degraded swedish texts via OpenRouter by injecting
   errors into cleaned texts from other datasets and save result to
   artifacts/inputs/degraded_responses.jsonl. Validate the rewrites and pair
   them with their originals in artifacts/interim/05_degraded_pairs.jsonl.
7. Shuffle and assign IDs to the combined training rows. Write train.jsonl and
   train_no_degraded.jsonl under artifacts/dataset.
   Copy orig_train.jsonl to dev.jsonl with the groups used as examples in the
   prompt in step 6 excluded. For later fine-tuning
   artifacts/inputs/orig_train.jsonl will be used directly.
"""

import logging
import random
from collections.abc import Iterable
from dataclasses import asdict

from sweden_bert.config import CONFIG, DATASET_DIR, INPUT_DIR, INTERIM_DIR, STANZA_DIR
from sweden_bert.data.annotate import annotate
from sweden_bert.data.dalaj_ged import DaLAJGEDDataset
from sweden_bert.data.dataset import Pair
from sweden_bert.data.degraded import EXCLUDED_DEV_GROUPS, degraded_pairs
from sweden_bert.data.filters import filter_pairs, filter_texts
from sweden_bert.data.jsonl import read_jsonl, write_jsonl
from sweden_bert.data.lexicon import Lexicon
from sweden_bert.data.saldo import SaldoLexicon
from sweden_bert.data.superlim import SuperLimDataset
from sweden_bert.data.synthetic import synthetic_pairs

log = logging.getLogger(__name__)

DEV_FILE = DATASET_DIR / "dev.jsonl"


def pair_examples(pairs: Iterable[Pair]) -> Iterable[dict]:
    for pair in pairs:
        yield from pair.examples()


def create_train_datasets(groups: list[list[Pair]]) -> None:
    examples = list(pair_examples(pair for group in groups for pair in group))
    random.Random(CONFIG.seed).shuffle(examples)
    rows = [{"id": index, **row} for index, row in enumerate(examples)]
    write_jsonl(DATASET_DIR / "train.jsonl", rows)
    write_jsonl(
        DATASET_DIR / "train_no_degraded.jsonl",
        (row for row in rows if row["source"] != "degraded"),
    )


def run_pipeline() -> None:
    starter_file = INPUT_DIR / "orig_train.jsonl"
    annotations = INTERIM_DIR / "04_annotated.jsonl"
    responses = INPUT_DIR / "degraded_responses.jsonl"

    if not starter_file.is_file():
        raise FileNotFoundError(f"Missing preprocessing input: {starter_file}")

    starter = list(read_jsonl(starter_file))

    dalaj, superlim, saldo = DaLAJGEDDataset(), SuperLimDataset(), SaldoLexicon()
    for source in (dalaj, superlim, saldo):
        source.download()

    pairs = dalaj.pairs()
    texts = dalaj.clean_texts() + superlim.clean_texts()
    write_jsonl(INTERIM_DIR / "02_pairs.jsonl", map(asdict, pairs))
    write_jsonl(INTERIM_DIR / "02_dalaj_pairs.jsonl", pair_examples(pairs))
    write_jsonl(INTERIM_DIR / "02_clean_texts.jsonl", map(asdict, texts))

    dalaj_rows = filter_pairs(pairs)
    clean = filter_texts(texts)
    write_jsonl(INTERIM_DIR / "03_dalaj_pairs.jsonl", pair_examples(dalaj_rows))
    write_jsonl(INTERIM_DIR / "03_clean_texts.jsonl", map(asdict, clean))
    log.info(f"Kept {len(dalaj_rows)} DaLAJ pairs and {len(clean)} clean texts")

    if annotations.is_file():
        log.info(f"Reusing annotations from {annotations}")
    else:
        annotate(clean, annotations, STANZA_DIR)

    synthetic = synthetic_pairs(clean, annotations, Lexicon.from_saldo(saldo))
    write_jsonl(INTERIM_DIR / "05_synthetic_pairs.jsonl", pair_examples(synthetic))
    degraded = degraded_pairs(clean, responses, starter)
    write_jsonl(INTERIM_DIR / "05_degraded_pairs.jsonl", pair_examples(degraded))

    create_train_datasets([dalaj_rows, synthetic, degraded])
    # don't include sentences used for degraded responses generation into dev dataset
    write_jsonl(DEV_FILE, (row for row in starter if row["group"] not in EXCLUDED_DEV_GROUPS))


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    run_pipeline()


if __name__ == "__main__":
    main()
