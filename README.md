# Sweden BERT

The repository contains the data pipeline and training code to fine-tune a
ModernBERT models on swedish sentences for grammatical correctness assessment.

To run predictions on the final modal:
```
python predict.py --input test.jsonl --output scores.jsonl
```

To reproduce all steps run:
```
1. uv sync && source .venv/bin/activate
2. uv run data-pipeline
3. # export HF_TOKEN="..."
4. HF_HUB_DISABLE_XET=1 uv run hf download AI-Sweden-Models/ModernBERT-base --revision 0bf738233da3c1bd32bc88cdbeb2c2c01dbac0eb
5. HF_HUB_DISABLE_XET=1 uv run hf download AI-Sweden-Models/ModernBERT-large --revision 0a09cfa4497b5bd27de448bdfee168f300dea96d
3. uv run training base
3. uv run training large
3. uv run evaluation artifacts/models/base
3. uv run evaluation artifacts/models/large
3. uv run training degraded
3. uv run training starter
3. uv run evaluation artifacts/models/starter --split test
```
