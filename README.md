# DETRIAL

DETRIAL is a post-retrieval patient-trial ranking pipeline. It separates two
ranking decisions that are often conflated in trial matching:

1. whether a trial is clinically relevant to the patient's condition;
2. whether the patient appears compatible with the trial eligibility criteria.

This public-release folder follows the same lightweight style as the TrialGPT
repository: benchmark-derived inputs, the main DETRIAL pipeline code, and the
cached final prediction files needed to reproduce the main ranking results.
Model weights are released separately on Hugging Face. Generated PFR/CFR
factoid files are not released; they can be regenerated with the scripts in this
repository. The release intentionally excludes manuscript figure scripts,
exploratory analyses, stress-test scripts, cost-analysis scripts, internal
training logs, generated factoid caches, and server-specific checkpoint
symlinks.

## Repository Layout

```text
DETrial/
  detrial/
    generate_pfr.py        # patient-status factoid generation
    generate_cfr.py        # criterion-logic factoid generation
    infer_ranker.py        # fast two-ranker inference
    evaluate_rankings.py   # NDCG@10/P@10 evaluation
    train_ranker.py        # optional supervised ranker training
    ranker_inputs.py       # main-model PFR+CFR ranker inputs
  artifacts/
    main_predictions/
      detrial_main_*.json  # cached final logits for main-result reproduction
  dataset/
    train/
    sigir/
    trec_2021/
    trec_2022/
  results/
    .gitkeep
  DATA_PROVENANCE.md
  MODEL_RELEASE.md
  THIRD_PARTY_NOTICES.md
  MANIFEST_SHA256.txt
  LICENSE
  requirements.txt
```

## Data

The `dataset/` directory contains benchmark-derived data used by the main
ranking experiments and retraining recipe:

- `dataset/train/train.jsonl`: 25,000 supervised patient-trial pairs.
- `dataset/{sigir,trec_2021,trec_2022}/retrieved_trials.json`: fixed retrieved
  candidates used for downstream ranking.
- `dataset/{sigir,trec_2021,trec_2022}/qrels/test.tsv`: benchmark relevance
  judgments.

The `artifacts/main_predictions/` directory contains the cached final
prediction files used to reproduce the main ranking metrics. The `results/`
directory is reserved for newly generated outputs when rerunning factoid
generation or ranker inference.

These files are provided for research reproducibility. They are derived from
public patient-trial matching benchmark resources and the TrialGPT-retrieved
candidate setting. See `DATA_PROVENANCE.md` and `THIRD_PARTY_NOTICES.md` for
source attribution, third-party data notes, and file-level provenance. The
DETRIAL code license does not supersede any terms associated with the original
benchmark resources.

## Install

```bash
pip install -r requirements.txt
```

The original experiments used PyTorch, Transformers, vLLM, and A100 GPUs. The
ranker inference script supports multi-GPU execution through `torchrun`.

## Model Weights

The main DETRIAL ranker weights should be released as Hugging Face model
repositories rather than tracked in GitHub. The recommended layout is two model
repositories:

- `YOUR_HF_NAMESPACE/detrial-relevance-ranker`
- `YOUR_HF_NAMESPACE/detrial-eligibility-ranker`

This keeps the GitHub repository small and uses the standard model-distribution
workflow for large Transformer checkpoints. Generated PFR/CFR factoid files are
not distributed as model or data artifacts.

After upload, either download the two model repositories locally:

```bash
mkdir -p models/relevance_ranker models/eligibility_ranker
huggingface-cli download YOUR_HF_NAMESPACE/detrial-relevance-ranker \
  --local-dir models/relevance_ranker
huggingface-cli download YOUR_HF_NAMESPACE/detrial-eligibility-ranker \
  --local-dir models/eligibility_ranker
```

or pass the Hugging Face model IDs directly to `detrial/infer_ranker.py` with
`--allow-remote-model-download`.

## Reproduce Main Ranking Results

The fastest way to verify the main manuscript ranking results is to evaluate
the cached prediction logits:

```bash
python3 detrial/evaluate_rankings.py artifacts/main_predictions/detrial_main_ --gamma 2
```

Expected output:

```text
sigir: NDCG@10=0.6696, P@10=0.4966, num_queries=58
trec_2021: NDCG@10=0.8685, P@10=0.8520, num_queries=75
trec_2022: NDCG@10=0.8116, P@10=0.7950, num_queries=50
average: NDCG@10=0.7833, P@10=0.7145, gamma=2
```

The evaluation score is
`relevance_logit + gamma * eligibility_logit`; `gamma=2` is the manuscript
setting.

## Evaluate New Predictions

After running ranker inference, evaluate new prediction files by passing the
common filename prefix:

```bash
python3 detrial/evaluate_rankings.py \
  results/ranker_rerun/twobinary_Qwen3-4B-2507-complete_pfr-Qwen3-4B-2507_detrial-two-binary-main_ \
  --gamma 2
```

## Run Ranker Inference

Before inference, generate PFR and CFR factoids locally with the commands below
or provide files in the same `results/pfr/` and `results/cfr/` layout. Then
provide paths to the trained relevance and eligibility rankers, downloaded from
Hugging Face or produced by retraining.

```bash
torchrun --nproc_per_node=8 detrial/infer_ranker.py \
  --model-id detrial-two-binary-main \
  --relevance-model-path models/relevance_ranker \
  --eligibility-model-path models/eligibility_ranker \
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

To load model weights directly from Hugging Face instead of local directories,
replace the two model paths with the two model IDs and add
`--allow-remote-model-download`.

Evaluate the rerun by passing the generated filename prefix to
`detrial/evaluate_rankings.py`. Use `--gamma 2` for the manuscript setting.

## Generate Factoids

Patient-status factoids:

```bash
python3 detrial/generate_pfr.py \
  --model_path /path/to/Qwen3-4B-Instruct-2507 \
  --model_name Qwen3-4B-2507 \
  --corpora sigir trec_2021 trec_2022 \
  --use_chat_template \
  --overwrite
```

Criterion-logic factoids:

```bash
python3 detrial/generate_cfr.py \
  sigir trec_2021 trec_2022 \
  Qwen3-4B-2507 \
  /path/to/Qwen3-4B-Instruct-2507 \
  8 \
  256 \
  --save-every-pair 512
```

## Train Rankers

The training script is provided for retraining reproducibility. By default it
reads `dataset/train/train.jsonl`, which contains 25,000 benchmark-derived
supervised patient-trial pairs. You can point it elsewhere with `--data_dir` or
`DETRIAL_TRAIN_DATA_DIR`.

Relevance ranker:

```bash
DETRIAL_MODEL_OUTPUT_ROOT=models \
torchrun --nproc_per_node=8 detrial/train_ranker.py \
  --binary_task relevance \
  --model_path /path/to/Qwen3-4B-Instruct-2507 \
  --bf16 \
  --trials_per_patient 16 \
  --forward_chunk_size 8 \
  --gradient_accumulation_steps 2 \
  --max_length 4096 \
  --learning_rate 5e-6 \
  --num_train_epochs 3
```

Eligibility ranker:

```bash
DETRIAL_MODEL_OUTPUT_ROOT=models \
torchrun --nproc_per_node=8 detrial/train_ranker.py \
  --binary_task eligibility \
  --model_path /path/to/Qwen3-4B-Instruct-2507 \
  --bf16 \
  --trials_per_patient 16 \
  --forward_chunk_size 8 \
  --gradient_accumulation_steps 2 \
  --max_length 4096 \
  --learning_rate 5e-6 \
  --num_train_epochs 3
```
