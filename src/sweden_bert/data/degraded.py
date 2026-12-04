"""Generate and cache degraded passages, then validate them for training."""

import json
import logging
import os
import random
from dataclasses import asdict
from pathlib import Path

from sweden_bert.config import CONFIG
from sweden_bert.data.dataset import CleanText, Pair
from sweden_bert.data.jsonl import read_jsonl, write_jsonl
from sweden_bert.data.text import normalize

log = logging.getLogger(__name__)
# Ids of texts from original train.jsonl that we use as examples in the prompt
# for generating degraded texts with LLM
FEWSHOT_IDS = (447, 444, 23)
EXCLUDED_DEV_GROUPS = frozenset(FEWSHOT_IDS)
MODEL = "google/gemini-3.8-flash"
BATCH_SIZE = 10
N_PASSAGES = 1000
MIN_WORDS = 15
N_ERRORS = 4


SYSTEM_PROMPT = """\
You create training data for a Swedish grammaticality classifier.

For each Swedish passage you get, write a heavily degraded version: Swedish that reads fluently
at a glance but falls apart on inspection, like a weak machine translation. Requirements:
- Keep the topic, roughly the same length and many of the content words.
- Combine at least four different kinds of errors, for example: verb-second violations,
  misplaced negation or adverbs, missing or wrong definite forms, gender and adjective agreement
  errors, wrong verb forms or tenses, missing subjects, conjunctions or function words, wrong
  prepositions, wrong pronoun case.
- Also let the meaning break down in places: odd word choices or nonsense compounds, clauses
  run together without structure, references that point nowhere.
- Start with a capital letter and end with the same final punctuation as the original. Don't
  add punctuation characters the original doesn't have (no new quote or dash styles).
  No word lists, no English, no comments.
- Vary the errors between passages; don't reuse the same pattern every time.

Examples of the target style (human-written, shown without their originals):
{examples}

Return JSON: {{"items": [{{"id": <passage id>, "degraded": "<text>", "errors": ["<short error description>", ...]}}]}}
with one item per input passage."""  # noqa: E501 (prompt text)

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "degraded_passages",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"},
                            "degraded": {"type": "string"},
                            "errors": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["id", "degraded", "errors"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    },
}


def _punctuation(text: str) -> set[str]:
    return {char for char in text if not (char.isalnum() or char.isspace())}


def _valid(original: str, degraded: str) -> bool:
    return (
        bool(degraded)
        and degraded != original
        and degraded[0].isupper()
        and degraded[-1] == original[-1]
        and _punctuation(degraded) <= _punctuation(original)
        and 0.6 <= len(degraded.split()) / len(original.split()) <= 1.4
    )


def _generate_missing(
    texts: list[CleanText],
    missing: list[int],
    cached: list[dict],
    cache: Path,
    starter: list[dict],
) -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"Set OPENROUTER_API_KEY to generate {len(missing)} missing degraded responses "
            f"for {cache}"
        )

    from openrouter import OpenRouter

    examples = {row["id"]: row["text"] for row in starter}
    prompt = SYSTEM_PROMPT.format(
        examples="\n".join(f"- {examples[index]}" for index in FEWSHOT_IDS)
    )
    model = os.environ.get("OPENROUTER_MODEL", MODEL)
    client = OpenRouter(api_key=api_key)
    for start in range(0, len(missing), BATCH_SIZE):
        batch = missing[start : start + BATCH_SIZE]
        passages = "\n".join(
            json.dumps({"id": index, "text": texts[index].text}, ensure_ascii=False)
            for index in batch
        )
        result = client.chat.send(
            model=model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": passages},
            ],
            reasoning={"effort": "medium"},
            temperature=1.0,
            seed=CONFIG.seed,
            response_format=RESPONSE_FORMAT,
        )
        items = json.loads(result.choices[0].message.content)["items"]
        by_id = {item["id"]: item for item in items}
        if len(items) != len(by_id) or by_id.keys() != set(batch):
            raise ValueError(
                f"OpenRouter returned unexpected passage IDs for batch starting at {start}"
            )
        cached.extend(
            {
                "passage_id": index,
                **asdict(texts[index]),
                "degraded": by_id[index]["degraded"],
                "errors": by_id[index]["errors"],
                "model": model,
            }
            for index in batch
        )
        write_jsonl(cache, cached)
        log.info(
            f"Cached {min(start + BATCH_SIZE, len(missing))} / {len(missing)} "
            "new degraded responses"
        )


def degraded_pairs(texts: list[CleanText], cache: Path, starter: list[dict]) -> list[Pair]:
    eligible = [index for index, text in enumerate(texts) if len(text.text.split()) >= MIN_WORDS]
    limit = min(N_PASSAGES, len(eligible))
    eligible_ids = set(eligible)
    cached = list(read_jsonl(cache)) if cache.exists() else []
    seen = set()
    for row in cached:
        index = row["passage_id"]
        if (
            index not in eligible_ids
            or index in seen
            or texts[index] != CleanText(row["text"], row["source"])
        ):
            raise ValueError(f"Unexpected degraded response for passage {index}")
        seen.add(index)

    if len(cached) > limit:
        raise ValueError(f"Degraded response cache has more than {limit} passages")
    if len(cached) < limit:
        random.Random(CONFIG.seed).shuffle(eligible)
        missing = [index for index in eligible if index not in seen][: limit - len(cached)]
        _generate_missing(texts, missing, cached, cache, starter)

    pairs = []
    for row in cached:
        original, degraded = row["text"], normalize(row["degraded"])
        if _valid(original, degraded):
            pairs.append(
                Pair(
                    f"degraded-{row['passage_id']}",
                    original,
                    degraded,
                    ("degraded",),
                    "degraded",
                    N_ERRORS,
                )
            )
    return pairs
