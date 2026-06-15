# DETRIAL Model Release

The recommended public release pattern is:

- GitHub: code, benchmark-derived training/evaluation files, and cached main
  prediction logits.
- Hugging Face: the two main DETRIAL ranker checkpoints.
- Not released: generated PFR/CFR factoid files.

## Hugging Face Model Repositories

Publish the two rankers as separate Hugging Face model repositories:

```text
ycd373266/detrial-relevance-ranker
ycd373266/detrial-eligibility-ranker
```

Separate repositories keep loading simple:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("ycd373266/detrial-relevance-ranker")
relevance = AutoModelForSequenceClassification.from_pretrained(
    "ycd373266/detrial-relevance-ranker"
)
eligibility = AutoModelForSequenceClassification.from_pretrained(
    "ycd373266/detrial-eligibility-ranker"
)
```

The DETRIAL inference script can also load these directly:

```bash
torchrun --nproc_per_node=8 detrial/infer_ranker.py \
  --model-id detrial-two-binary-main \
  --relevance-model-path ycd373266/detrial-relevance-ranker \
  --eligibility-model-path ycd373266/detrial-eligibility-ranker \
  --allow-remote-model-download \
  --corpora sigir trec_2021 trec_2022 \
  --matching-model Qwen3-4B-2507-complete \
  --patient-profile-model Qwen3-4B-2507 \
  --patient-profile-version v3 \
  --gamma 2 \
  --batch-size 20 \
  --max-length 16384 \
  --length-bucket \
  --output-dir results/ranker_rerun \
  --overwrite
```

This command assumes PFR and CFR files have already been generated locally under
`results/pfr/` and `results/cfr/`.

## Files to Upload

For each ranker repository, upload the Hugging Face checkpoint files required by
`AutoModelForSequenceClassification` and `AutoTokenizer`, including:

```text
config.json
model.safetensors
tokenizer.json
tokenizer_config.json
chat_template.jinja
```

Training-state files such as `trainer_state.json` and `training_args.bin` may be
included for transparency, but they are not required for inference.

## Factoids

Generated PFR/CFR factoid files are not published. Readers who rerun inference
should regenerate them locally with `detrial/generate_pfr.py` and
`detrial/generate_cfr.py`. Readers who only want to verify the reported ranking
metrics can evaluate the cached prediction logits in `artifacts/main_predictions/`.

## Upload Commands

The upload commands for the two repositories are:

```bash
hf upload ycd373266/detrial-relevance-ranker \
  /path/to/relevance_checkpoint .

hf upload ycd373266/detrial-eligibility-ranker \
  /path/to/eligibility_checkpoint .
```
