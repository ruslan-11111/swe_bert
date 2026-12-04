"""Score texts with a fine-tuned model."""

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from sweden_bert.config import CONFIG


class Scorer:
    def __init__(self, model: str = CONFIG.published_model):
        torch.set_float32_matmul_precision("high")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # The published model is loaded at its pinned commit; other models at their latest version.
        revision = CONFIG.published_revision if model == CONFIG.published_model else None
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(model, revision=revision)
            .to(self.device)
            .eval()
        )
        self.batch_size = CONFIG.scoring_batch_size

    @torch.inference_mode()
    def __call__(self, texts: list[str]) -> list[float]:
        """Return sigmoid(logit) per text."""
        order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
        scores = [0.0] * len(texts)

        for start in range(0, len(order), self.batch_size):
            batch = order[start : start + self.batch_size]

            inputs = self.tokenizer(
                [texts[index] for index in batch],
                padding=True,
                truncation=True,
                max_length=CONFIG.scoring_max_length,
                return_tensors="pt",
            ).to(self.device)

            logits = self.model(**inputs).logits.squeeze(-1)

            for index, score in zip(batch, torch.sigmoid(logits).tolist()):
                scores[index] = score

        return scores
