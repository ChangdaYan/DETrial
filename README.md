# DETRIAL

DETRIAL is a post-retrieval patient-trial ranking pipeline that models clinical relevance and eligibility compatibility with two separate supervised rankers. Patient-status factoids (PFR) and criterion-logic factoids (CFR) provide auxiliary evidence, and the final ranking score is `relevance_logit + 2 * eligibility_logit`.

## Repository Layout

```text
detrial/
  generate_pfr.py        Patient-status factoid generation
  generate_cfr.py        Criterion-logic factoid generation
  train_ranker.py        Relevance or eligibility ranker training
  infer_ranker.py        Two-ranker inference
  ranker_inputs.py       Input construction for the two rankers
  evaluate_rankings.py   NDCG@10 and P@10 evaluation
artifacts/main_predictions/
  detrial_main_*.json    Cached main-result logits
dataset/
  train/                  Supervised training pairs
  sigir/                  SIGIR evaluation data
  trec_2021/              TREC 2021 evaluation data
  trec_2022/              TREC 2022 evaluation data
```

## Installation

```bash
pip install -r requirements.txt
```

## Main-Result Evaluation

The cached predictions contain only the relevance and eligibility logits. Run:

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

## Pipeline Scripts

`generate_pfr.py` and `generate_cfr.py` generate the two auxiliary factoid representations from the fixed retrieved patient-trial candidates. `train_ranker.py` trains either the one-logit relevance ranker or the one-logit eligibility ranker with binary cross-entropy. `infer_ranker.py` applies local relevance and eligibility ranker directories to PFR/CFR-enhanced inputs. Command-line options are documented through each script's `--help` interface.

Model checkpoints and generated factoid caches are not distributed in this review repository. The cached logits are included so that the main ranking metrics can be checked without model weights or factoid generation.

## Data

The repository contains benchmark-derived training and evaluation files from the public SIGIR and TREC Clinical Trials collections, together with fixed TrialGPT-retrieved candidate sets. Source details are provided in `DATA_PROVENANCE.md`.
