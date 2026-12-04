import argparse
import json
import logging
import time
from dataclasses import asdict

import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from sweden_bert.config import CONFIG, MODELS_DIR, RunConfig
from sweden_bert.data.jsonl import read_jsonl

log = logging.getLogger(__name__)


def make_deterministic(seed: int) -> None:
    set_seed(seed)
    torch.use_deterministic_algorithms(True)


def train(name: str, run: RunConfig) -> None:
    make_deterministic(CONFIG.seed)
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device {device}")

    tokenizer = AutoTokenizer.from_pretrained(run.model, revision=run.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        run.model,
        revision=run.revision,
        num_labels=1,
        classifier_pooling="cls",
    ).to(device)

    def collate(batch: list[tuple[str, float]]) -> tuple[dict, torch.Tensor]:
        texts, targets = zip(*batch)
        inputs = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=CONFIG.training_max_length,
            return_tensors="pt",
        )
        return inputs, torch.tensor(targets)

    examples = [(row["text"], row["score"]) for row in read_jsonl(run.data)]
    loader = DataLoader(
        examples,
        batch_size=CONFIG.training_batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(CONFIG.seed),
    )

    total_steps = len(loader) * run.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=CONFIG.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(CONFIG.warmup_ratio * total_steps), total_steps
    )
    log.info(f"Training {run.model} on {len(examples)} examples for {total_steps} steps")

    started = time.time()
    model.train()
    step = 0

    for _ in range(run.epochs):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(**inputs).logits.squeeze(-1)
            loss = binary_cross_entropy_with_logits(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1
            if step % 100 == 0 or step == total_steps:
                log.info(f"step {step}/{total_steps} loss {loss.item():.4f}")

    output_dir = MODELS_DIR / name
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    summary = {
        **asdict(CONFIG),
        **asdict(run),
        "train_examples": len(examples),
        "seconds": time.time() - started,
    }
    del summary["runs"]

    summary_path = output_dir / "run.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))

    log.info(f"Saved {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=CONFIG.runs)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    train(args.run, CONFIG.runs[args.run])


if __name__ == "__main__":
    main()
