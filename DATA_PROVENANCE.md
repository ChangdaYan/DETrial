# DETRIAL Data Provenance

This repository contains the benchmark-derived files needed to reproduce the
main DETRIAL downstream reranking results and to retrain the two supervised
rankers. The files are provided for research reproducibility with attribution
to the original benchmark providers and TrialGPT.

The DETRIAL code license does not supersede any terms associated with the
original benchmark resources.

## Main Files

| Path | Description | Source | Role |
|---|---|---|---|
| `dataset/train/train.jsonl` | Supervised training set with 25,000 patient-trial pairs. Each row contains `query_id`, `corpus_id`, a prompted text input, and a three-level label. | Authors' processed training file derived from public patient-trial matching benchmark resources. | Required for retraining. |
| `dataset/sigir/qrels/test.tsv` | SIGIR test relevance judgments used for ranking evaluation. | SIGIR 2016 patient-trial matching benchmark / TrialGPT-compatible preprocessing. | Required for evaluation. |
| `dataset/trec_2021/qrels/test.tsv` | TREC Clinical Trials 2021 relevance judgments used for ranking evaluation. | TREC Clinical Trials 2021 / TrialGPT-compatible preprocessing. | Required for evaluation. |
| `dataset/trec_2022/qrels/test.tsv` | TREC Clinical Trials 2022 relevance judgments used for ranking evaluation. | TREC Clinical Trials 2022 / TrialGPT-compatible preprocessing. | Required for evaluation. |
| `dataset/sigir/retrieved_trials.json` | Fixed retrieved candidates used for SIGIR downstream reranking. | TrialGPT-retrieved candidate setting over the public SIGIR benchmark. | Required for rerunning inference. |
| `dataset/trec_2021/retrieved_trials.json` | Fixed retrieved candidates used for TREC 2021 downstream reranking. | TrialGPT-retrieved candidate setting over the public TREC 2021 benchmark. | Required for rerunning inference. |
| `dataset/trec_2022/retrieved_trials.json` | Fixed retrieved candidates used for TREC 2022 downstream reranking. | TrialGPT-retrieved candidate setting over the public TREC 2022 benchmark. | Required for rerunning inference. |
| `artifacts/main_predictions/detrial_main_*.json` | Cached final DETRIAL prediction logits for the three evaluation cohorts. | Authors' model outputs. | Required for fast main-result reproduction without rerunning inference. |

## Training Set Summary

`dataset/train/train.jsonl` contains:

- 25,000 patient-trial pairs.
- 37 unique training patients.
- 14,218 unique trial identifiers.
- Label distribution: 7,500 irrelevant pairs, 7,500 excluded pairs, and 10,000 eligible pairs.
- SHA256: `e6231708dff01e4ecfbe7cb8fc999a3d3ec8e954ad5f6b1f610ec0a52d82d276`.

The training file is included because retraining the supervised relevance and
eligibility rankers requires the same patient-trial inputs and labels used in
the manuscript experiments.

## Original Benchmark Resources

Users should consult and cite the original benchmark resources:

- SIGIR 2016 patient-trial matching collection:
  <https://data.csiro.au/collection/csiro:17152>
- TREC Clinical Trials 2021:
  <https://www.trec-cds.org/2021.html>
- TREC Clinical Trials 2022:
  <https://www.trec-cds.org/2022.html>
- TrialGPT release:
  <https://github.com/ncbi-nlp/TrialGPT>

## Reproducibility Checks

File checksums are listed in `MANIFEST_SHA256.txt`. The main cached prediction
files can be evaluated with:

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
