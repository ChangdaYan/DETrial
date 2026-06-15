#!/usr/bin/env python3
"""Run DETRIAL's main two-ranker inference pipeline.

The public release keeps only the main input setting: original patient/trial
text plus both PFR and CFR auxiliary evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from .ranker_inputs import TrialDataset, collate_fn, run_inference_two_models
except ImportError:  # Allows `python detrial/infer_ranker.py`.
    from ranker_inputs import TrialDataset, collate_fn, run_inference_two_models


CORPORA = ["sigir", "trec_2021", "trec_2022"]
REPO_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def atomic_json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    os.replace(tmp, path)


def setup_dist():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return distributed, rank, world_size, device


def barrier(distributed: bool) -> None:
    if distributed:
        dist.barrier()


def broadcast_done_pids(distributed: bool, done_pids: set[str]) -> set[str]:
    if not distributed:
        return done_pids
    payload = [sorted(done_pids) if dist.get_rank() == 0 else []]
    dist.broadcast_object_list(payload, src=0)
    return set(payload[0])


def output_path(output_dir: Path, matching_model: str, pfr_model: str, model_id: str, corpus: str) -> Path:
    return output_dir / f"twobinary_{matching_model}_pfr-{pfr_model}_{model_id}_{corpus}.json"


def pfr_path(args, corpus: str) -> Path:
    suffix = "" if args.patient_profile_version.lower() in {"none", "null", "no", ""} else f"_{args.patient_profile_version}"
    return args.patient_profile_dir / f"patient_profiles_{corpus}_{args.patient_profile_model}{suffix}.json"


def build_samples_for_corpus(args, corpus: str, done_pids: set[str], is_main: bool):
    corpus_data = load_json(args.data_root / corpus / "retrieved_trials.json")
    corpus_data = [row for row in corpus_data if str(row["patient_id"]) not in done_pids]
    if args.max_patients_per_corpus > 0:
        corpus_data = corpus_data[: args.max_patients_per_corpus]

    cfr_file = args.matching_results_base / f"{args.matching_model}_{corpus}.json"
    pfr_file = pfr_path(args, corpus)
    cfr_results = load_json(cfr_file)
    pfr_results = load_json(pfr_file)

    if is_main:
        print(f"[{corpus}] retrieved candidates: {args.data_root / corpus / 'retrieved_trials.json'}", flush=True)
        print(f"[{corpus}] CFR: {cfr_file}", flush=True)
        print(f"[{corpus}] PFR: {pfr_file}", flush=True)
        print(f"[{corpus}] patients_to_process={len(corpus_data)}", flush=True)

    dataset = TrialDataset(corpus_data=corpus_data, cfr_results=cfr_results, pfr_results=pfr_results)
    samples = list(dataset.samples)
    if args.length_bucket:
        samples.sort(key=lambda item: len(item[2]) + len(item[3]))
    if args.max_samples_per_corpus > 0:
        samples = samples[: args.max_samples_per_corpus]
    return samples


def infer_corpus(args, tokenizer, model_relevance, model_eligibility, corpus: str, rank: int, world_size: int, distributed: bool, device, is_main: bool):
    final_path = output_path(args.output_dir, args.matching_model, args.patient_profile_model, args.model_id, corpus)
    shard_dir = args.output_dir / "_shards" / final_path.stem
    shard_dir.mkdir(parents=True, exist_ok=True)

    if is_main and final_path.exists() and not args.overwrite:
        existing_output = load_json(final_path)
        done_pids = {str(pid) for pid in existing_output}
    else:
        existing_output = {}
        done_pids = set()
    done_pids = broadcast_done_pids(distributed, done_pids)

    samples = build_samples_for_corpus(args, corpus, done_pids, is_main)
    rank_samples = samples[rank::world_size]
    if is_main:
        print(f"[{corpus}] total_samples={len(samples)}, world_size={world_size}", flush=True)

    loader = DataLoader(
        rank_samples,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=lambda batch: collate_fn(batch, tokenizer, args.max_length),
        drop_last=False,
    )

    shard_path = shard_dir / f"rank{rank:03d}.jsonl"
    start = time.time()
    written = 0
    with shard_path.open("w", encoding="utf-8") as f:
        progress = tqdm(loader, desc=f"[rank {rank}] {corpus}", disable=not is_main)
        for patient_ids, trial_ids, encoded_relevance, encoded_eligibility in progress:
            labels, scores, debug_infos, score_strings = run_inference_two_models(
                model_relevance=model_relevance,
                model_eligibility=model_eligibility,
                encoded_relevance=encoded_relevance,
                encoded_eligibility=encoded_eligibility,
                device=device,
                gamma=args.gamma,
            )
            for pid, trial_id, label, score, debug, score_string in zip(
                patient_ids, trial_ids, labels, scores, debug_infos, score_strings
            ):
                record = {
                    "patient_id": pid,
                    "trial_id": trial_id,
                    "answer": label,
                    "score": score,
                    "str_score": score_string,
                    "relevance_logit": debug["relevance_logit"],
                    "eligibility_logit": debug["eligibility_logit"],
                    "relevance_prob": debug["relevance_prob"],
                    "eligibility_prob": debug["eligibility_prob"],
                    "raw_ranking_score": debug["raw_ranking_score"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1

    with (shard_dir / f"rank{rank:03d}.done.json").open("w", encoding="utf-8") as f:
        json.dump({"rank": rank, "records": written, "elapsed_seconds": time.time() - start}, f, indent=2)

    barrier(distributed)

    if is_main:
        output = existing_output
        merged: dict[str, dict[str, Any]] = {}
        for shard in sorted(shard_dir.glob("rank*.jsonl")):
            with shard.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    patient_id = str(row.pop("patient_id"))
                    trial_id = str(row.pop("trial_id"))
                    merged.setdefault(patient_id, {})
                    merged[patient_id].setdefault(trial_id, row)

        for patient_id, trial_records in merged.items():
            sorted_items = sorted(
                trial_records.items(),
                key=lambda item: -float(item[1]["raw_ranking_score"]),
            )
            output[patient_id] = {trial_id: record for trial_id, record in sorted_items}

        atomic_json_dump(output, final_path)
        print(f"[{corpus}] wrote {final_path}", flush=True)

    barrier(distributed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="detrial-two-binary-main")
    parser.add_argument("--relevance-model-path", type=Path, required=True)
    parser.add_argument("--eligibility-model-path", type=Path, required=True)
    parser.add_argument(
        "--allow-remote-model-download",
        action="store_true",
        help="Allow Transformers to download model weights from Hugging Face model repositories.",
    )
    parser.add_argument("--corpora", nargs="+", default=CORPORA)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--matching-model", default="Qwen3-4B-2507-complete")
    parser.add_argument("--matching-results-base", type=Path, default=REPO_ROOT / "results" / "cfr")
    parser.add_argument("--patient-profile-model", default="Qwen3-4B-2507")
    parser.add_argument("--patient-profile-version", default="v3")
    parser.add_argument("--patient-profile-dir", type=Path, default=REPO_ROOT / "results" / "pfr")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--length-bucket", action="store_true")
    parser.add_argument("--max-patients-per-corpus", type=int, default=0)
    parser.add_argument("--max-samples-per-corpus", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "ranker_rerun")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    distributed, rank, world_size, device = setup_dist()
    is_main = rank == 0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True

    if is_main:
        print(f"DETRIAL ranker inference: world_size={world_size}, device={device}", flush=True)

    local_files_only = not args.allow_remote_model_download
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.relevance_model_path),
        use_fast=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_relevance = AutoModelForSequenceClassification.from_pretrained(
        str(args.relevance_model_path),
        num_labels=1,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=local_files_only,
    ).to(device)
    model_relevance.config.pad_token_id = tokenizer.pad_token_id
    model_relevance.eval()

    model_eligibility = AutoModelForSequenceClassification.from_pretrained(
        str(args.eligibility_model_path),
        num_labels=1,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=local_files_only,
    ).to(device)
    model_eligibility.config.pad_token_id = tokenizer.pad_token_id
    model_eligibility.eval()

    for corpus in args.corpora:
        infer_corpus(
            args=args,
            tokenizer=tokenizer,
            model_relevance=model_relevance,
            model_eligibility=model_eligibility,
            corpus=corpus,
            rank=rank,
            world_size=world_size,
            distributed=distributed,
            device=device,
            is_main=is_main,
        )

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
