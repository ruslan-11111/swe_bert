"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl [--model HUB_ID_OR_PATH]

Input lines: {"id": ..., "text": "..."}. Output lines: {"id": ..., "score": <float in [0, 1]>}.
"""

import argparse
from pathlib import Path

from sweden_bert.config import CONFIG
from sweden_bert.data.jsonl import read_jsonl, write_jsonl
from sweden_bert.scoring import Scorer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=CONFIG.published_model)
    args = parser.parse_args()

    rows = list(read_jsonl(args.input))
    scores = Scorer(args.model)([row["text"] for row in rows])
    write_jsonl(
        args.output, ({"id": row["id"], "score": score} for row, score in zip(rows, scores))
    )


if __name__ == "__main__":
    main()
