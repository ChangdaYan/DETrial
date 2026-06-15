"""Input construction and scoring helpers for the main DETRIAL ranker.

The ranker input combines original patient/trial text with both generated
evidence blocks: patient-status factoids (PFR) and criterion-logic factoids
(CFR). The ranking score is relevance_logit + gamma * eligibility_logit.
"""

from __future__ import annotations

import re
from typing import Any

import torch
from torch.utils.data import Dataset

try:
    from nltk.tokenize import sent_tokenize
except Exception:  # pragma: no cover - only used if nltk is unavailable.
    sent_tokenize = None


def normalize_criteria(criteria: Any) -> str:
    if not criteria:
        return ""
    if isinstance(criteria, str):
        items = re.split(r"[\n;*-]", criteria)
    elif isinstance(criteria, list):
        items = criteria
    else:
        return ""

    cleaned = []
    for item in items:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text:
            continue
        text = re.sub(r"^\s*[-*\d).]+\s*", "", text)
        cleaned.append(text)
    return " ".join(f"{i + 1}. {text}" for i, text in enumerate(cleaned))


def safe_join_field(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(x) for x in value)
    return str(value)


def split_patient_sentences(patient_note: str) -> str:
    if sent_tokenize is not None:
        try:
            sentences = sent_tokenize(patient_note)
        except LookupError:
            sentences = re.split(r"(?<=[.!?])\s+", patient_note.strip())
    else:
        sentences = re.split(r"(?<=[.!?])\s+", patient_note.strip())

    sentences = [s.strip() for s in sentences if s.strip()]
    sentences.append(
        "The patient will provide informed consent, and will comply with the trial protocol without any practical issues."
    )
    return "\n".join(f"{idx}. {sentence}" for idx, sentence in enumerate(sentences))


def criterion_items(trial_info: dict[str, Any], kind: str) -> list[str]:
    raw = trial_info.get(f"{kind}_criteria")
    if raw is None:
        return []
    if isinstance(raw, str):
        items = raw.split("\n\n")
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return []

    cleaned = []
    for item in items:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if not text or len(text) < 5:
            continue
        lowered = text.lower()
        if "inclusion criteria" in lowered or "exclusion criteria" in lowered:
            continue
        cleaned.append(text)
    return cleaned


def parse_cfr_record(prediction: dict[str, Any], kind: str, index: str):
    data = prediction.get(kind, {}) if isinstance(prediction, dict) else {}
    if not isinstance(data, dict):
        return None
    value = data.get(index)
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None

    rationale, sentence_ids, label = value
    if not isinstance(rationale, str) or not rationale.strip():
        rationale = "UNKNOWN"
    if isinstance(sentence_ids, list):
        clean_ids = []
        for item in sentence_ids:
            if isinstance(item, int):
                clean_ids.append(item)
            elif isinstance(item, str) and item.strip().isdigit():
                clean_ids.append(int(item.strip()))
        sentence_ids = clean_ids
    else:
        sentence_ids = []
    if not isinstance(label, str) or not label.strip():
        label = "UNKNOWN"
    return rationale, sentence_ids, label


def format_cfr(prediction: dict[str, Any], trial_info: dict[str, Any]) -> str:
    lines = []
    for kind in ["inclusion", "exclusion"]:
        for idx, criterion in enumerate(criterion_items(trial_info, kind)):
            key = str(idx)
            lines.append(f"{kind} criterion {key}: {criterion}")
            parsed = parse_cfr_record(prediction, kind, key)
            if parsed is None:
                lines.append("\tPatient relevance: UNKNOWN")
                lines.append("\tPatient eligibility: UNKNOWN")
                continue
            rationale, sentence_ids, label = parsed
            lines.append(f"\tPatient relevance: {rationale}")
            if sentence_ids:
                lines.append(f"\tEvident sentences: {sentence_ids}")
            lines.append(f"\tPatient eligibility: {label}")
    return "\n".join(lines).strip()


def format_trial(trial_info: dict[str, Any]) -> str:
    diseases = safe_join_field(trial_info.get("diseases", trial_info.get("diseases_list", [])))
    return (
        f"Title: {trial_info.get('brief_title', trial_info.get('title', ''))}\n"
        f"Target conditions: {diseases}\n"
        f"Summary: {trial_info.get('brief_summary', '')}\n"
        f"Inclusion criteria: {normalize_criteria(trial_info.get('inclusion_criteria', []))}\n"
        f"Exclusion criteria: {normalize_criteria(trial_info.get('exclusion_criteria', []))}\n"
    )


def binary_task_text(task: str) -> str:
    if task == "relevance":
        return (
            "Task: Determine whether this patient is relevant to this clinical trial.\n"
            "Output 1 if the trial is relevant to the patient's condition, including both ELIGIBLE and EXCLUDED cases.\n"
            "Output 0 if the trial is IRRELEVANT to the patient.\n"
            "Output ONLY 0 or 1, nothing else."
        )
    if task == "eligibility":
        return (
            "Task: Determine whether this patient is eligible for this clinical trial.\n"
            "Output 1 if the patient is ELIGIBLE: meets all inclusion criteria and no exclusion criteria.\n"
            "Output 0 if the patient is not eligible, including both EXCLUDED and IRRELEVANT cases.\n"
            "Output ONLY 0 or 1, nothing else."
        )
    raise ValueError(f"Unknown task: {task}")


def build_ranker_input(
    patient_text: str,
    trial_info: dict[str, Any],
    cfr: dict[str, Any],
    pfr: str,
    task: str,
) -> str:
    pfr = pfr.strip()
    cfr_text = format_cfr(cfr, trial_info)
    auxiliary = (
        "Patient-status factoids:\n"
        f"{pfr}\n\n"
        "Criterion-logic factoids:\n"
        f"{cfr_text}"
    )
    return (
        "You are a helpful assistant for clinical trial recruitment. "
        "You will be given a patient note, a clinical trial, patient-status factoids, and criterion-logic factoids.\n\n"
        f"Patient note:\n{patient_text}\n\n"
        f"Clinical trial information:\n{format_trial(trial_info)}\n\n"
        f"Auxiliary information:\n{auxiliary}\n\n"
        "Note: The Patient-status factoids and Criterion-logic factoids above are generated auxiliary evidence. "
        "They are not ground truth and may be incomplete or incorrect. "
        "Use them only as supportive summaries. Base the final decision primarily on the original patient note "
        "and the clinical trial criteria. If either factoid block conflicts with the patient note or trial criteria, override it.\n\n"
        f"{binary_task_text(task)}"
    )


def safe_matching(cfr_results: dict[str, Any], patient_id: str, trial_id: str) -> dict[str, Any]:
    patient_block = cfr_results.get(patient_id, {})
    record = patient_block.get(trial_id, {}) if isinstance(patient_block, dict) else {}
    return record if isinstance(record, dict) else {}


def profile_text(pfr_results: dict[str, Any], patient_id: str) -> str:
    record = pfr_results.get(patient_id, "")
    if isinstance(record, dict):
        return record.get("profile", "")
    if isinstance(record, str):
        return record
    return ""


class TrialDataset(Dataset):
    """Patient-trial examples with fixed PFR+CFR auxiliary context."""

    def __init__(
        self,
        corpus_data: list[dict[str, Any]],
        cfr_results: dict[str, Any],
        pfr_results: dict[str, Any],
    ):
        self.samples = []
        for patient_record in corpus_data:
            patient_id = str(patient_record["patient_id"])
            patient_note = split_patient_sentences(patient_record["patient"])
            pfr = profile_text(pfr_results, patient_id)
            trials = patient_record["0"] + patient_record["1"] + patient_record["2"]
            for trial in trials:
                trial_id = str(trial["NCTID"])
                cfr = safe_matching(cfr_results, patient_id, trial_id)
                relevance_text = build_ranker_input(patient_note, trial, cfr, pfr, "relevance")
                eligibility_text = build_ranker_input(patient_note, trial, cfr, pfr, "eligibility")
                self.samples.append((patient_id, trial_id, relevance_text, eligibility_text))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_fn(batch, tokenizer, max_length: int):
    patient_ids, trial_ids, relevance_texts, eligibility_texts = zip(*batch)
    encoded_relevance = tokenizer(
        list(relevance_texts),
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
        pad_to_multiple_of=8,
    )
    encoded_eligibility = tokenizer(
        list(eligibility_texts),
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
        pad_to_multiple_of=8,
    )
    return list(patient_ids), list(trial_ids), encoded_relevance, encoded_eligibility


def forward_binary(model, encoded, device):
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**encoded).logits.squeeze(-1)
        probs = torch.sigmoid(logits)
    return logits, probs


def readable_label(relevance_prob: float, eligibility_prob: float) -> str:
    if eligibility_prob >= 0.5:
        return "ELIGIBLE"
    if relevance_prob >= 0.5:
        return "EXCLUDED"
    return "IRRELEVANT"


def run_inference_two_models(
    model_relevance,
    model_eligibility,
    encoded_relevance,
    encoded_eligibility,
    device,
    gamma: float = 2.0,
):
    relevance_logits, relevance_probs = forward_binary(model_relevance, encoded_relevance, device)
    eligibility_logits, eligibility_probs = forward_binary(model_eligibility, encoded_eligibility, device)
    ranking_scores = relevance_logits + gamma * eligibility_logits

    rel_logits = relevance_logits.detach().float().cpu().tolist()
    eli_logits = eligibility_logits.detach().float().cpu().tolist()
    rel_probs = relevance_probs.detach().float().cpu().tolist()
    eli_probs = eligibility_probs.detach().float().cpu().tolist()
    raw_scores = ranking_scores.detach().float().cpu().tolist()
    labels = [readable_label(rp, ep) for rp, ep in zip(rel_probs, eli_probs)]

    debug_info = []
    for rel_logit, eli_logit, rel_prob, eli_prob, raw_score in zip(
        rel_logits, eli_logits, rel_probs, eli_probs, raw_scores
    ):
        debug_info.append(
            {
                "relevance_logit": rel_logit,
                "eligibility_logit": eli_logit,
                "relevance_prob": rel_prob,
                "eligibility_prob": eli_prob,
                "raw_ranking_score": raw_score,
            }
        )

    score_strings = [f"{score:.6g}" for score in raw_scores]
    return labels, raw_scores, debug_info, score_strings
