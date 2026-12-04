"""Evaluate a fine-tuned model.

    uv run evaluation --split test # use final model
    uv run evaluation artifacts/models/base [--split dev test]

dev = artifacts/dataset/dev.jsonl, the starter training split minus the
      few-shot groups shown to the LLM (475 rows)
test = the starter test split (120 rows)

Reports Spearman and ROC-AUC.
"""

import argparse
import logging

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from sweden_bert.config import CONFIG, DATASET_DIR, INPUT_DIR
from sweden_bert.data.jsonl import read_jsonl
from sweden_bert.scoring import Scorer

log = logging.getLogger(__name__)

DEV_FILE = DATASET_DIR / "dev.jsonl"
TEST_FILE = INPUT_DIR / "orig_test.jsonl"
TEST_LABELS_FILE = INPUT_DIR / "orig_test_labels.jsonl"


def load_split(split: str) -> list[dict]:
    """Rows with text, true score and label ("good" or "poor")."""
    if split == "dev":
        return list(read_jsonl(DEV_FILE))

    labels = {row["id"]: row for row in read_jsonl(TEST_LABELS_FILE)}
    return [{**row, **labels[row["id"]]} for row in read_jsonl(TEST_FILE)]


def compute_metrics(rows: list[dict], predicted_scores: list[float]) -> dict[str, float]:
    true_scores = [row["score"] for row in rows]
    is_good = [row["label"] == "good" for row in rows]
    return {
        "spearman": spearmanr(true_scores, predicted_scores).statistic,
        "roc_auc": roc_auc_score(is_good, predicted_scores),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model",
        nargs="?",
        default=CONFIG.published_model,
    )
    parser.add_argument("--split", nargs="+", choices=["dev", "test"], default=["dev"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    scorer = Scorer(args.model)

    for split in args.split:
        rows = load_split(split)
        predicted_scores = scorer([row["text"] for row in rows])
        metrics = compute_metrics(rows, predicted_scores)

        log.info(
            f"{split} ({len(rows)} rows): "
            f"spearman {metrics['spearman']:.2f}, roc_auc {metrics['roc_auc']:.2f}"
        )


if __name__ == "__main__":
    main()
