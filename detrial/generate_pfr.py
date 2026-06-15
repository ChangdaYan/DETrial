#!/usr/bin/env python3
"""Generate patient-status factoids for DETRIAL."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import destroy_model_parallel

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_patient_profile_prompt(patient_text: str) -> tuple[str, str]:
    system_prompt = (
        "You are a clinical trial matching assistant. "
        "Your task is to analyze a patient note and produce a concise, structured patient profile "
        "for downstream clinical trial ranking."
    )

    user_prompt = f"""
Given the following patient note, generate a concise structured patient profile for downstream clinical trial ranking.

Important rules:
- Use ONLY information supported by the patient note.
- Do NOT invent diagnoses, lab results, medications, smoking status, allergies, family history, disease stage, performance status, or trial eligibility.
- Put a condition under "Confirmed diagnoses or conditions" only if the note explicitly states it as known, diagnosed, confirmed by testing, or part of past medical history.
- Put a condition under "Suspected diagnoses or differential diagnoses" if it is strongly suggested by symptoms, exam findings, imaging, labs, or clinical context, but is not explicitly confirmed.
- Rank suspected diagnoses by confidence and clinical importance. Put the strongest suspected diagnosis first.
- Avoid weak differentials that do not match the key findings.
- If the note strongly implies a classic diagnosis pattern, include it as suspected, not confirmed. Examples:
  - postpartum dyspnea with tachycardia, hypoxemia, or thrombotic risk -> possible pulmonary embolism / postpartum thromboembolism
  - low GnRH/testosterone with anosmia and delayed secondary sexual development -> possible Kallmann syndrome / hypogonadotropic hypogonadism
  - small soft pedunculated neck lesions -> possible acrochordons / skin tags
  - exertional syncope with asymmetric septal hypertrophy -> possible hypertrophic cardiomyopathy
  - acute exertional chest pain with radiation, nausea, diaphoresis, dyspnea, or nonspecific EKG changes -> possible acute coronary syndrome / myocardial ischemia
  - dysphagia, halitosis, and upper esophageal outpouching -> possible Zenker diverticulum / pharyngoesophageal diverticulum
- Put an item under "Explicitly negated conditions or risk factors" ONLY if the note explicitly denies it.
- If something is not mentioned, put it under "Missing but important information", NOT under negated conditions.
- Use "None" only when the note explicitly states absence, such as "takes no medications", "no smoking", or "no history of diabetes".
- Use "Not mentioned" when the note does not provide the information.
- Separate current medications from prior or recent treatments.
- Put only active medication use under "Current medications".
- Put surgeries, radiation, chemotherapy, procedures, and therapeutic interventions under "Prior or recent treatments".
- Do NOT put diagnostic tests, imaging studies, lab tests, ultrasound, angiography, biopsy findings, or physical exam findings under "Prior or recent treatments"; put them under "Test results or exam findings".
- For "Missing but important information", list ONLY information directly relevant to confirming the suspected/confirmed conditions or determining common clinical-trial matching for this patient's main disease area.
- Do NOT include generic missing fields such as molecular markers, measurable disease, organ function, infection status, or performance status unless they are directly relevant to this patient's main disease area.
- For trial-search intent, prefer specific disease concepts and clinically standard names over vague terms.
- For trial-search intent, if the diagnosis is not confirmed, prefer diagnostic, evaluation, screening, rule-out, monitoring, or risk-stratification topics rather than definitive treatment topics.
- Prefer definitive treatment topics only when the disease is confirmed or strongly established in the note.
- Do NOT over-exclude trial topics. Use "Lower priority trial topics" instead of absolute unsuitability unless there is a clear age, sex, disease, or setting mismatch.
- Keep each bullet short and factual.
- Do NOT mention any specific trial ID or trial title.
- Do NOT decide whether the patient is eligible for any specific trial.

Patient note:
{patient_text}

Output exactly in the following format:

Patient structured facts:
- Demographics:
- Presenting problem:
- Confirmed diagnoses or conditions:
- Suspected diagnoses or differential diagnoses:
- Symptoms and clinical features:
- Relevant positive risk factors:
- Explicitly negated conditions or risk factors:
- Current medications:
- Prior or recent treatments:
- Test results or exam findings:
- Missing but important information:

Patient trial-search intent:
- Most relevant disease concepts:
- High priority trial topics:
- Medium priority trial topics:
- Lower priority trial topics:
- Key uncertainty:
""".strip()

    return system_prompt, user_prompt


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def atomic_json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    os.replace(tmp, path)


def clean_generation(text: str) -> str:
    text = text.strip()
    for bad in ["<|im_end|>", "<|endoftext|>"]:
        text = text.replace(bad, "")
    return text.strip()


def unique_patients(corpus_data: list[dict[str, Any]]) -> list[dict[str, str]]:
    seen = set()
    rows = []
    for item in corpus_data:
        pid = str(item["patient_id"])
        if pid in seen:
            continue
        seen.add(pid)
        rows.append({"patient_id": pid, "patient": item["patient"]})
    return rows


def build_prompt(tokenizer, patient_text: str, use_chat_template: bool) -> str:
    system_prompt, user_prompt = build_patient_profile_prompt(patient_text)
    if use_chat_template:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"{system_prompt}\n\n{user_prompt}\n\nPatient profile:\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=Path, required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--corpora", nargs="+", required=True)
    parser.add_argument("--input_root", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "results" / "pfr")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    parser.add_argument("--use_chat_template", action="store_true")
    parser.add_argument("--no_chat_template", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
    use_chat_template = not args.no_chat_template

    args.output_dir.mkdir(parents=True, exist_ok=True)

    llm = LLM(
        model=str(args.model_path),
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=True,
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
    )

    try:
        for corpus in args.corpora:
            input_path = args.input_root / corpus / "retrieved_trials.json"
            output_path = args.output_dir / f"patient_profiles_{corpus}_{args.model_name}_v3.json"
            corpus_data = load_json(input_path)
            patients = unique_patients(corpus_data)

            if output_path.exists() and not args.overwrite:
                output = load_json(output_path)
            else:
                output = {}

            pending = [row for row in patients if row["patient_id"] not in output]
            print(
                f"[PFR vLLM] corpus={corpus} total_patients={len(patients)} "
                f"existing={len(output)} pending={len(pending)} output={output_path}",
                flush=True,
            )

            for start in tqdm(range(0, len(pending), args.batch_size), desc=f"PFR {corpus}"):
                batch = pending[start:start + args.batch_size]
                prompts = [
                    build_prompt(tokenizer, row["patient"], use_chat_template=use_chat_template)
                    for row in batch
                ]
                generations = llm.generate(prompts, sampling_params, use_tqdm=True)
                for row, gen in zip(batch, generations):
                    text = gen.outputs[0].text if gen.outputs else ""
                    output[row["patient_id"]] = {
                        "patient": row["patient"],
                        "profile": clean_generation(text),
                    }
                atomic_json_dump(output, output_path)

            print(f"[PFR vLLM] saved {len(output)} profiles to {output_path}", flush=True)
    finally:
        destroy_model_parallel()


if __name__ == "__main__":
    main()
