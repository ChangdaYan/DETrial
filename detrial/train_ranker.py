"""Train the two DETRIAL binary rankers."""

import os
import random
import argparse
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from torch.utils.data import Sampler, DataLoader

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    AutoConfig,
    TrainerCallback,
    default_data_collator,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def norm_label(y):
    """Normalize benchmark labels to 0=irrelevant, 1=excluded, 2=eligible."""
    if isinstance(y, int):
        return y
    if isinstance(y, float):
        return int(y)

    s = str(y).strip().lower()
    mp = {
        "0": 0,
        "irrelevant": 0,
        "not_relevant": 0,
        "not relevant": 0,

        "1": 1,
        "excluded": 1,
        "exclude": 1,
        "ineligible": 1,
        "not eligible": 1,

        "2": 2,
        "eligible": 2,
    }
    if s not in mp:
        raise ValueError(f"Unknown label: {y}")
    return mp[s]


def label_counter(dataset):
    return Counter(norm_label(y) for y in dataset["label"])


def build_binary_label(original_label, binary_task):
    y = norm_label(original_label)

    if binary_task == "relevance":
        # irrelevant vs excluded/eligible
        return int(y >= 1)

    if binary_task == "eligibility":
        # masked eligibility:
        # label=0 should have been filtered out before preprocessing.
        # label=1 excluded/ineligible -> 0
        # label=2 eligible -> 1
        if y == 0:
            raise ValueError(
                "label=0 should be masked out for binary_task='eligibility'. "
                "Please filter dataset before preprocessing."
            )
        return int(y == 2)

    raise ValueError("binary_task must be relevance or eligibility")


def binary_label_counter(dataset, binary_task):
    return Counter(build_binary_label(y, binary_task) for y in dataset["label"])


def keep_relevant_for_eligibility(example):
    """Keep clinically related examples for the eligibility ranker."""
    return norm_label(example["label"]) >= 1


def maybe_filter_dataset_for_binary_task(train_dataset, binary_task, num_proc=4):
    if binary_task != "eligibility":
        return train_dataset

    print("\n[Masked Eligibility] Filtering out label=0 irrelevant examples.")
    print(f"  Train before filter: {len(train_dataset)} | label dist: {dict(label_counter(train_dataset))}")

    train_dataset = train_dataset.filter(
        keep_relevant_for_eligibility,
        num_proc=num_proc,
        desc="Filter train label>=1 for masked eligibility",
    )

    print(f"  Train after  filter: {len(train_dataset)} | label dist: {dict(label_counter(train_dataset))}")

    return train_dataset


class BinaryBCELoss(torch.nn.Module):
    def __init__(self, pos_weight=None):
        super().__init__()
        self.pos_weight_value = pos_weight

    def forward(self, logits, labels, return_parts=False):
        logits = logits.squeeze(-1)
        labels = labels.float()

        pos_weight = None
        if self.pos_weight_value is not None:
            pos_weight = torch.tensor(
                [self.pos_weight_value],
                dtype=logits.dtype,
                device=logits.device,
            )

        loss = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=pos_weight,
        )

        if return_parts:
            with torch.no_grad():
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).long()
                acc = (preds == labels.long()).float().mean()
                pos_rate = labels.mean()
                pred_pos_rate = preds.float().mean()
            return loss, acc.detach(), pos_rate.detach(), pred_pos_rate.detach()

        return loss


class DistributedGroupedTrialBatchSampler(Sampler):
    def __init__(self, dataset, trials_per_patient=8, seed=42, drop_last_group=True):
        super().__init__()
        self.dataset = dataset
        self.trials_per_patient = trials_per_patient
        self.seed = seed
        self.epoch = 0
        self.drop_last_group = drop_last_group

        if dist.is_available() and dist.is_initialized():
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
        else:
            self.rank = 0
            self.world_size = 1

        self.patient_to_indices = defaultdict(list)
        for idx in range(len(dataset)):
            qid = int(dataset[idx]["query_ids"])
            self.patient_to_indices[qid].append(idx)

        self.groups = []
        self.num_batches = 0
        self._build_groups()

    def set_epoch(self, epoch):
        self.epoch = epoch
        self._build_groups()

    def _build_groups(self):
        rng = random.Random(self.seed + self.epoch)
        all_groups = []
        dropped_trials_inside_patient = 0

        for _, idxs in self.patient_to_indices.items():
            idxs = idxs.copy()
            rng.shuffle(idxs)

            if self.drop_last_group:
                usable = (len(idxs) // self.trials_per_patient) * self.trials_per_patient
                dropped_trials_inside_patient += len(idxs) - usable
                idxs = idxs[:usable]

                for i in range(0, usable, self.trials_per_patient):
                    all_groups.append(idxs[i:i + self.trials_per_patient])
            else:
                for i in range(0, len(idxs), self.trials_per_patient):
                    all_groups.append(idxs[i:i + self.trials_per_patient])

        rng.shuffle(all_groups)

        total_groups_before_trim = len(all_groups)
        usable_num_groups = (total_groups_before_trim // self.world_size) * self.world_size
        dropped_groups_for_world = total_groups_before_trim - usable_num_groups

        all_groups = all_groups[:usable_num_groups]
        groups_per_rank = usable_num_groups // self.world_size if self.world_size > 0 else 0

        start = self.rank * groups_per_rank
        end = start + groups_per_rank
        self.groups = all_groups[start:end]
        self.num_batches = len(self.groups)

        total_trials = len(self.dataset)
        dropped_ratio = dropped_trials_inside_patient / max(1, total_trials)

        print(
            f"[Rank {self.rank}] patients={len(self.patient_to_indices)} "
            f"| trials_per_group={self.trials_per_patient} "
            f"| total_groups_before_trim={total_groups_before_trim} "
            f"| dropped_patient_tail_trials={dropped_trials_inside_patient} "
            f"| dropped_patient_tail_ratio={dropped_ratio:.4f} "
            f"| dropped_groups_for_world={dropped_groups_for_world} "
            f"| groups_per_rank={groups_per_rank} "
            f"| epoch={self.epoch}"
        )

    def __iter__(self):
        for group in self.groups:
            yield group

    def __len__(self):
        return self.num_batches


class GroupedBatchSamplerEpochCallback(TrainerCallback):
    def on_epoch_begin(self, args, state, control, train_dataloader=None, **kwargs):
        if train_dataloader is None:
            return control

        batch_sampler = getattr(train_dataloader, "batch_sampler", None)
        if batch_sampler is not None and hasattr(batch_sampler, "set_epoch"):
            epoch = int(state.epoch) if state.epoch is not None else 0
            batch_sampler.set_epoch(epoch)

        return control


class BinaryRankingTrainer(Trainer):
    def __init__(
        self,
        *args,
        loss_fn=None,
        trials_per_patient=8,
        forward_chunk_size=1,
        drop_last_group=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_fn = loss_fn or BinaryBCELoss()
        self.trials_per_patient = trials_per_patient
        self.forward_chunk_size = forward_chunk_size
        self.drop_last_group = drop_last_group

    def _make_collator(self):
        def collate_fn(features):
            query_ids = torch.tensor(
                [int(f["query_ids"]) for f in features],
                dtype=torch.long,
            )

            model_features = []
            for f in features:
                x = {k: v for k, v in f.items() if k != "query_ids"}
                model_features.append(x)

            batch = default_data_collator(model_features)
            batch["query_ids"] = query_ids
            return batch

        return collate_fn

    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        batch_sampler = DistributedGroupedTrialBatchSampler(
            dataset=self.train_dataset,
            trials_per_patient=self.trials_per_patient,
            seed=self.args.seed,
            drop_last_group=self.drop_last_group,
        )

        return DataLoader(
            self.train_dataset,
            batch_sampler=batch_sampler,
            collate_fn=self._make_collator(),
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        query_ids = inputs.pop("query_ids", None)

        if query_ids is not None:
            query_ids_list = query_ids.tolist()
        else:
            query_ids_list = None

        batch_size = labels.size(0)

        chunk_size = self.forward_chunk_size if self.forward_chunk_size is not None else batch_size
        chunk_size = max(1, min(chunk_size, batch_size))

        logits_chunks = []
        first_outputs = None

        for start in range(0, batch_size, chunk_size):
            end = min(start + chunk_size, batch_size)

            chunk_inputs = {}
            for k, v in inputs.items():
                if torch.is_tensor(v):
                    chunk_inputs[k] = v[start:end]
                else:
                    chunk_inputs[k] = v

            chunk_outputs = model(**chunk_inputs)
            logits_chunks.append(chunk_outputs.logits)

            if first_outputs is None:
                first_outputs = chunk_outputs

        logits = torch.cat(logits_chunks, dim=0)

        loss, batch_acc, pos_rate, pred_pos_rate = self.loss_fn(
            logits,
            labels,
            return_parts=True,
        )

        is_rank0 = (not dist.is_initialized()) or dist.get_rank() == 0
        if is_rank0 and self.state.global_step < 10:
            probs = torch.sigmoid(logits.squeeze(-1)).detach().float().cpu().numpy()
            labels_np = labels.detach().cpu().numpy()

            print("\n===== Binary Batch Debug =====")
            print("Batch size:", batch_size)
            print("Forward chunk size:", chunk_size)

            if query_ids_list is not None:
                print("Batch query distribution:", Counter(query_ids_list))

            print("labels:", labels_np.tolist())
            print("probs :", np.round(probs, 3).tolist())
            print(
                f"batch_acc={float(batch_acc.cpu()):.4f}, "
                f"pos_rate={float(pos_rate.cpu()):.4f}, "
                f"pred_pos_rate={float(pred_pos_rate.cpu()):.4f}"
            )

        self.log({
            "loss": float(loss.detach().cpu()),
            "batch_acc": float(batch_acc.cpu()),
            "pos_rate": float(pos_rate.cpu()),
            "pred_pos_rate": float(pred_pos_rate.cpu()),
        })

        return (loss, first_outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    logits = logits.squeeze(-1)

    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(int)

    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)

    try:
        auroc = roc_auc_score(labels, probs)
    except Exception:
        auroc = 0.5

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": auroc,
    }


class SaveHFCheckpointCallback(TrainerCallback):
    def __init__(self, steps_to_save):
        self.steps_to_save = set(steps_to_save)

    def on_step_end(self, args, state, control, **kwargs):
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return control

        if state.global_step in self.steps_to_save:
            save_dir = os.path.join(args.output_dir, f"hf_checkpoint_step{state.global_step}")
            os.makedirs(save_dir, exist_ok=True)

            print(f"\n>>> Saving checkpoint at step {state.global_step}: {save_dir}")

            kwargs["model"].save_pretrained(save_dir)

            tokenizer = kwargs.get("processing_class") or kwargs.get("tokenizer")
            if tokenizer is not None:
                tokenizer.save_pretrained(save_dir)

        return control


def load_training_data(data_dir=None):
    repo_root = os.path.dirname(os.path.dirname(__file__))
    if data_dir is None:
        data_dir = os.environ.get(
            "DETRIAL_TRAIN_DATA_DIR",
            os.path.join(repo_root, "dataset", "train"),
        )
    train_data_path = os.path.join(data_dir, "train.jsonl")

    print(f"train data path: {train_data_path}")

    train_dataset = load_dataset("json", data_files=train_data_path)["train"].shuffle(seed=42)

    return train_dataset


def setup_tokenizer(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def rewrite_prompt_for_binary(input_text, binary_task):
    if binary_task == "relevance":
        new_task = (
            "Task: Determine whether this patient is relevant to this clinical trial.\n"
            "Output 1 if the trial is relevant to the patient's condition, including both ELIGIBLE and EXCLUDED cases.\n"
            "Output 0 if the trial is IRRELEVANT to the patient.\n"
            "Output ONLY 0 or 1, nothing else."
        )
    else:
        new_task = (
            "Task: Determine whether this patient is eligible for this clinical trial.\n"
            "This eligibility model is trained only on clinically relevant trials.\n"
            "Output 1 if the patient is ELIGIBLE: meets all inclusion criteria and no exclusion criteria.\n"
            "Output 0 if the patient is EXCLUDED or INELIGIBLE: relevant to the trial topic but fails inclusion criteria or meets exclusion criteria.\n"
            "Output ONLY 0 or 1, nothing else."
        )

    marker = "Task: Decide one of three labels"
    idx = input_text.find(marker)

    if idx >= 0:
        return input_text[:idx].rstrip() + "\n\n" + new_task

    return input_text.rstrip() + "\n\n" + new_task


def preprocess_function(
    examples,
    tokenizer,
    qid_to_int,
    binary_task,
    max_length=512,
    rewrite_prompt=True,
):
    if rewrite_prompt:
        texts = [rewrite_prompt_for_binary(x, binary_task) for x in examples["input"]]
    else:
        texts = examples["input"]

    model_inputs = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )

    model_inputs["labels"] = [
        build_binary_label(y, binary_task)
        for y in examples["label"]
    ]

    model_inputs["query_ids"] = [
        qid_to_int[str(q)]
        for q in examples["query_id"]
    ]

    return model_inputs


def train(
    model_path,
    train_dataset,
    binary_task="relevance",
    use_bf16=True,
    pos_weight=None,
    trials_per_patient=8,
    gradient_accumulation_steps=1,
    forward_chunk_size=1,
    learning_rate=5e-6,
    num_train_epochs=1,
    max_length=4096,
    deepspeed_config=None,
    drop_last_group=True,
):
    num_labels = 1

    config = AutoConfig.from_pretrained(model_path)
    config.num_labels = num_labels
    config.problem_type = "multi_label_classification"

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        config=config,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
        ignore_mismatched_sizes=True,
    )

    if hasattr(model, "score"):
        in_features = model.score.in_features
        model.score = torch.nn.Linear(in_features, num_labels, bias=False)
    elif hasattr(model, "classifier"):
        in_features = model.classifier.in_features
        model.classifier = torch.nn.Linear(in_features, num_labels, bias=True)
    else:
        raise ValueError("Unknown classification head: expected model.score or model.classifier")

    model.config.num_labels = num_labels
    model.config.problem_type = "multi_label_classification"

    tokenizer = setup_tokenizer(model_path)
    model.config.pad_token_id = tokenizer.pad_token_id

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model_name = model_path.rstrip("/").split("/")[-1]

    binary_task_name = binary_task
    if binary_task == "eligibility":
        binary_task_name = "eligibility-masked-label0"

    repo_root = os.path.dirname(os.path.dirname(__file__))
    model_output_root = os.environ.get("DETRIAL_MODEL_OUTPUT_ROOT", os.path.join(repo_root, "models"))
    output_dir = os.path.join(
        model_output_root,
        f"{model_name}-binary-{binary_task_name}",
    )

    training_args = TrainingArguments(
        remove_unused_columns=False,
        output_dir=output_dir,

        per_device_train_batch_size=1,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=gradient_accumulation_steps,
        eval_accumulation_steps=1,

        learning_rate=learning_rate,
        weight_decay=0.01,
        max_grad_norm=1.0,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",

        bf16=use_bf16,
        num_train_epochs=num_train_epochs,

        save_strategy="epoch",
        save_only_model=True,

        eval_strategy="no",

        logging_steps=1,
        report_to="tensorboard",

        dataloader_num_workers=4,
        dataloader_pin_memory=True,

        deepspeed=deepspeed_config,
        load_best_model_at_end=False,

        seed=42,
        data_seed=42,
    )

    loss_fn = BinaryBCELoss(pos_weight=pos_weight)

    print(
        f"\n[Binary Task] {binary_task}"
        f"\n  relevance:"
        f"\n    label 0 -> 0"
        f"\n    label 1 -> 1"
        f"\n    label 2 -> 1"
        f"\n  eligibility MASKED:"
        f"\n    filter out label 0 before training"
        f"\n    label 1 -> 0"
        f"\n    label 2 -> 1"
        f"\n  num_labels=1, loss=BCEWithLogitsLoss"
        f"\n  pos_weight={pos_weight}"
        f"\n[Batch] grouped-by-patient"
        f"\n  trials_per_patient={trials_per_patient}"
        f"\n  forward_chunk_size={forward_chunk_size}"
        f"\n  grad_acc={gradient_accumulation_steps}"
        f"\n  max_length={max_length}"
        f"\n  output_dir={output_dir}"
        f"\nTrainingArguments: {training_args}"
    )

    trainer = BinaryRankingTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        loss_fn=loss_fn,
        data_collator=default_data_collator,
        trials_per_patient=trials_per_patient,
        forward_chunk_size=forward_chunk_size,
        drop_last_group=drop_last_group,
    )

    trainer.add_callback(GroupedBatchSamplerEpochCallback())
    trainer.add_callback(SaveHFCheckpointCallback([]))

    trainer.train()

    return trainer


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=None)

    parser.add_argument(
        "--binary_task",
        type=str,
        required=True,
        choices=["relevance", "eligibility"],
        help=(
            "relevance: label 0 -> 0, label 1/2 -> 1; "
            "eligibility: filter label 0, then label 1 -> 0, label 2 -> 1"
        ),
    )

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--trials_per_patient", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--forward_chunk_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--num_train_epochs", type=float, default=1)
    parser.add_argument("--pos_weight", type=float, default=None)

    parser.add_argument(
        "--keep_last_group",
        action="store_true",
        help="Keep incomplete patient groups. Not recommended with DeepSpeed ZeRO-3 + chunked forward.",
    )

    parser.add_argument("--deepspeed_config", type=str, default=None)

    parser.add_argument(
        "--map_num_proc",
        type=int,
        default=4,
        help="num_proc for dataset filter/map.",
    )

    args = parser.parse_args()

    train_dataset = load_training_data(args.data_dir)

    print(f"Train size raw: {len(train_dataset)}")
    print(f"Original train label dist raw: {dict(label_counter(train_dataset))}")

    train_dataset = maybe_filter_dataset_for_binary_task(
        train_dataset=train_dataset,
        binary_task=args.binary_task,
        num_proc=args.map_num_proc,
    )

    print(f"\nTrain size used: {len(train_dataset)}")
    print(f"Train label dist used: {dict(label_counter(train_dataset))}")

    train_binary_dist = binary_label_counter(train_dataset, args.binary_task)

    print(f"Train binary label dist ({args.binary_task}): {dict(train_binary_dist)}")

    if args.pos_weight is None:
        neg = train_binary_dist.get(0, 0)
        pos = train_binary_dist.get(1, 0)
        auto_pos_weight = neg / max(1, pos)

        print(f"[Info] Suggested pos_weight = neg/pos = {auto_pos_weight:.4f}")
        print("[Info] Current pos_weight=None. Pass --pos_weight if positive class needs reweighting.")

    all_qids = sorted(set(str(q) for q in train_dataset["query_id"]))

    qid_to_int = {qid: i for i, qid in enumerate(all_qids)}
    print(f"Total unique query_ids after filtering: {len(qid_to_int)}")

    tokenizer = setup_tokenizer(args.model_path)

    def preprocess_fn(examples):
        return preprocess_function(
            examples,
            tokenizer=tokenizer,
            qid_to_int=qid_to_int,
            binary_task=args.binary_task,
            max_length=args.max_length,
            rewrite_prompt=True,
        )

    train_dataset = train_dataset.map(
        preprocess_fn,
        batched=True,
        num_proc=args.map_num_proc,
        desc="Tokenize train",
    )

    train_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels", "query_ids"],
    )

    train(
        model_path=args.model_path,
        train_dataset=train_dataset,
        binary_task=args.binary_task,
        use_bf16=args.bf16,
        pos_weight=args.pos_weight,
        trials_per_patient=args.trials_per_patient,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        forward_chunk_size=args.forward_chunk_size,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_length=args.max_length,
        deepspeed_config=args.deepspeed_config,
        drop_last_group=not args.keep_last_group,
    )


if __name__ == "__main__":
    main()
