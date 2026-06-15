#!/usr/bin/env python3
"""Evaluate DETRIAL two-ranker prediction files.

The ranking score is:

    score = relevance_logit + gamma * eligibility_logit

where gamma defaults to 2. This is the only fusion rule used by the public
evaluation script.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path


CORPORA = ["sigir", "trec_2021", "trec_2022"]


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if line_no == 0 and parts[0].lower() in {"query-id", "query_id", "qid"}:
                continue
            if len(parts) < 3:
                raise ValueError(f"Bad qrels line in {path}: {line}")
            qid, docid, score = parts[0], parts[1], parts[2]
            qrels.setdefault(qid, {})[docid] = int(float(score))
    return qrels


def gain(label: int) -> float:
    return float(label)


def dcg_at_k(labels: list[int], k: int) -> float:
    total = 0.0
    for idx, label in enumerate(labels[:k], start=1):
        total += gain(label) / math.log2(idx + 1)
    return total


def ndcg_at_10(ranked_labels: list[int], ideal_labels: list[int]) -> float:
    ideal = dcg_at_k(sorted(ideal_labels, reverse=True), 10)
    if ideal <= 0:
        return 0.0
    return dcg_at_k(ranked_labels, 10) / ideal


def precision_at_10(ranked_labels: list[int], ideal_labels: list[int]) -> float:
    max_label = max(ideal_labels) if ideal_labels else 0
    if max_label <= 0:
        return 0.0
    return sum(ranked_labels[:10]) / (10.0 * max_label)


def score_record(record: dict, gamma: float) -> float:
    try:
        rel = float(record["relevance_logit"])
        eli = float(record["eligibility_logit"])
    except KeyError as exc:
        raise KeyError(
            "Prediction records must contain relevance_logit and eligibility_logit."
        ) from exc
    return rel + gamma * eli


def evaluate_corpus(predictions: dict, qrels: dict[str, dict[str, int]], gamma: float) -> dict[str, float]:
    ndcg_values = []
    p_values = []

    for qid, doc_labels in qrels.items():
        patient_preds = predictions.get(qid, {})
        scored = []
        for docid, record in patient_preds.items():
            if docid not in doc_labels:
                continue
            scored.append((docid, score_record(record, gamma)))

        scored.sort(key=lambda item: item[1], reverse=True)
        ranked_labels = [doc_labels[docid] for docid, _ in scored]
        ideal_labels = list(doc_labels.values())

        ndcg_values.append(ndcg_at_10(ranked_labels, ideal_labels))
        p_values.append(precision_at_10(ranked_labels, ideal_labels))

    return {
        "num_queries": float(len(qrels)),
        "ndcg@10": sum(ndcg_values) / len(ndcg_values) if ndcg_values else 0.0,
        "p@10": sum(p_values) / len(p_values) if p_values else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "input_prefix",
        help=(
            "Prediction file prefix. The script reads "
            "{prefix}sigir.json, {prefix}trec_2021.json, and {prefix}trec_2022.json."
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("DETRIAL_DATA_ROOT", Path(__file__).resolve().parents[1] / "dataset")),
        help="Root directory containing <corpus>/qrels/test.tsv.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=2.0,
        help="Eligibility-logit weight in relevance_logit + gamma * eligibility_logit.",
    )
    args = parser.parse_args()

    all_metrics = {}
    for corpus in CORPORA:
        pred_path = Path(f"{args.input_prefix}{corpus}.json")
        qrels_path = args.data_root / corpus / "qrels" / "test.tsv"
        predictions = load_json(pred_path)
        qrels = load_qrels(qrels_path)
        metrics = evaluate_corpus(predictions, qrels, args.gamma)
        all_metrics[corpus] = metrics
        print(
            f"{corpus}: "
            f"NDCG@10={metrics['ndcg@10']:.4f}, "
            f"P@10={metrics['p@10']:.4f}, "
            f"num_queries={int(metrics['num_queries'])}"
        )

    avg_ndcg = sum(m["ndcg@10"] for m in all_metrics.values()) / len(all_metrics)
    avg_p = sum(m["p@10"] for m in all_metrics.values()) / len(all_metrics)
    print(f"average: NDCG@10={avg_ndcg:.4f}, P@10={avg_p:.4f}, gamma={args.gamma:g}")


if __name__ == "__main__":
    main()
