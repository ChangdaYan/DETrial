# -*- coding: utf-8 -*-
__author__ = "qiao"

"""
Global-batch TrialGPT matching with detailed logging and one tqdm progress bar per corpus.

核心逻辑：
1. 不再按 patient 一批一批送入模型；
2. 将整个 corpus 内所有 patient-trial pair 展平成全局 pair 队列；
3. 对所有 pair 全局 batch 运行 inclusion 判断；
4. 对所有 pair 全局 batch 运行 exclusion 判断；
5. inclusion 和 exclusion 都成功的 pair 才写入 output；
6. 每累计 save_every_pair 个成功 pair 落盘一次；
7. 初始全量 pass 完成后，再对所有失败 pair 统一 retry；
8. 每次 retry temperature += 0.2；
9. retry 阶段可以使用更大的 retry_batch_size；
10. 每个数据集显示一个所有 pending pair 的 tqdm 总进度条，total = pending_pairs * 2。
"""

import argparse
import copy
import json
import os
import re
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Tuple

from nltk.tokenize import sent_tokenize
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


# =============================================================================
# Logging
# =============================================================================

def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str):
    # tqdm.write 避免普通 print 打乱进度条
    tqdm.write(f"[{now_str()}] {msg}")


def format_seconds(seconds: float) -> str:
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def percent(num: int, den: int) -> str:
    if den == 0:
        return "0.00%"
    return f"{num / den * 100:.2f}%"


# =============================================================================
# Original prompt construction logic
# =============================================================================

def parse_criteria(criteria):
    output = ""
    criteria = criteria.split("\n\n")

    idx = 0
    for criterion in criteria:
        criterion = criterion.strip()

        if "inclusion criteria" in criterion.lower() or "exclusion criteria" in criterion.lower():
            continue

        if len(criterion) < 5:
            continue

        output += f"{idx}. {criterion}\n"
        idx += 1

    return output


def print_trial(
    trial_info: dict,
    inc_exc: str,
) -> str:
    """Given a dict of trial information, returns a string of trial."""

    trial = f"Title: {trial_info['brief_title']}\n"
    trial += f"Target diseases: {', '.join(trial_info['diseases_list'])}\n"
    trial += f"Interventions: {', '.join(trial_info['drugs_list'])}\n"
    trial += f"Summary: {trial_info['brief_summary']}\n"

    if inc_exc == "inclusion":
        trial += "Inclusion criteria:\n %s\n" % parse_criteria(trial_info["inclusion_criteria"])
    elif inc_exc == "exclusion":
        trial += "Exclusion criteria:\n %s\n" % parse_criteria(trial_info["exclusion_criteria"])

    return trial


def get_matching_prompt(
    trial_info: dict,
    inc_exc: str,
    patient: str,
) -> str:
    """Output the prompt."""
    prompt = (
        f"You are a helpful assistant for clinical trial recruitment. "
        f"Your task is to compare a given patient note and the {inc_exc} criteria "
        f"of a clinical trial to determine the patient's eligibility at the criterion level.\n"
    )

    if inc_exc == "inclusion":
        prompt += (
            "The factors that allow someone to participate in a clinical study are called inclusion criteria. "
            "They are based on characteristics such as age, gender, the type and stage of a disease, "
            "previous treatment history, and other medical conditions.\n"
        )

    elif inc_exc == "exclusion":
        prompt += (
            "The factors that disqualify someone from participating are called exclusion criteria. "
            "They are based on characteristics such as age, gender, the type and stage of a disease, "
            "previous treatment history, and other medical conditions.\n"
        )

    prompt += f"You should check the {inc_exc} criteria one-by-one, and output the following three elements for each criterion:\n"
    prompt += (
        f"\tElement 1. For each {inc_exc} criterion, briefly generate your reasoning process: "
        "First, judge whether the criterion is not applicable (not very common), where the patient does not meet the premise of the criterion. "
        "Then, check if the patient note contains direct evidence. If so, judge whether the patient meets or does not meet the criterion. "
        "If there is no direct evidence, try to infer from existing evidence, and answer one question: "
        "If the criterion is true, is it possible that a good patient note will miss such information? "
        "If impossible, then you can assume that the criterion is not true. Otherwise, there is not enough information.\n"
    )
    prompt += (
        f"\tElement 2. If there is relevant information, you must generate a list of relevant sentence IDs in the patient note. "
        "If there is no relevant information, you must annotate an empty list.\n"
    )
    prompt += f"\tElement 3. Classify the patient eligibility for this specific {inc_exc} criterion: "

    if inc_exc == "inclusion":
        prompt += (
            'the label must be chosen from {"not applicable", "not enough information", "included", "not included"}. '
            '"not applicable" should only be used for criteria that are not applicable to the patient. '
            '"not enough information" should be used where the patient note does not contain sufficient information for making the classification. '
            'Try to use as less "not enough information" as possible because if the note does not mention a medically important fact, '
            'you can assume that the fact is not true for the patient. '
            '"included" denotes that the patient meets the inclusion criterion, while "not included" means the reverse.\n'
        )
    elif inc_exc == "exclusion":
        prompt += (
            'the label must be chosen from {"not applicable", "not enough information", "excluded", "not excluded"}. '
            '"not applicable" should only be used for criteria that are not applicable to the patient. '
            '"not enough information" should be used where the patient note does not contain sufficient information for making the classification. '
            'Try to use as less "not enough information" as possible because if the note does not mention a medically important fact, '
            'you can assume that the fact is not true for the patient. '
            '"excluded" denotes that the patient meets the exclusion criterion and should be excluded in the trial, while "not excluded" means the reverse.\n'
        )

    prompt += "You should output the reasoning and JSON answer using the following format:\n"
    prompt += "<think>...your reasoning here...</think>\n"
    prompt += "<answer>...your JSON dict here...</answer>\n"
    prompt += (
        "You should output the JSON dict exactly formatted as: "
        "dict{str(criterion_number): list[str(element_1_brief_reasoning), "
        "list[int(element_2_sentence_id)], str(element_3_eligibility_label)]}."
    )
    prompt += "Do not include anything outside the <think> and <answer> tags."

    user_prompt = f"Here is the patient note, each sentence is led by a sentence_id:\n{patient}\n\n"
    user_prompt += f"Here is the clinical trial:\n{print_trial(trial_info, inc_exc)}\n\n"
    user_prompt += "Plain JSON output:"

    return prompt, user_prompt


# =============================================================================
# Validation helpers
# =============================================================================

def clean_json_text(text: str) -> str:
    """清理 JSON 文本，去除 markdown 代码块、多余空白等。"""
    if not text:
        return ""
    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    text = text.strip("`").strip()
    return text


def extract_answer_content(raw_text: str) -> str:
    """Extract the JSON answer block and remove reasoning tags before parsing."""
    if raw_text is None:
        return ""

    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL)

    answer_match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL)
    if answer_match:
        return answer_match.group(1).strip()

    return clean_json_text(text)


def validate_response_format(response_text: str, inc_exc: str, verbose: bool = False):
    """
    验证响应格式是否符合要求。

    返回:
        is_valid: bool
        parsed_data: dict or None
        error_msg: str
    """
    try:
        cleaned = clean_json_text(response_text)

        if not cleaned:
            return False, None, "Empty response after cleaning"

        if cleaned.count("{") != cleaned.count("}"):
            return False, None, (
                f"Unbalanced braces: {cleaned.count('{')} open, {cleaned.count('}')} close"
            )

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            return False, None, f"JSON decode error: {str(e)}"

        if not isinstance(data, dict):
            return False, None, f"Not a dict, got {type(data)}"

        if len(data) == 0:
            return False, None, "Empty dict"

        if inc_exc == "inclusion":
            valid_labels = {"not applicable", "not enough information", "included", "not included"}
        else:
            valid_labels = {"not applicable", "not enough information", "excluded", "not excluded"}

        for key, value in data.items():
            if not isinstance(key, str):
                return False, None, f"Key '{key}' is not a string"

            if not isinstance(value, list):
                return False, None, f"Value for key '{key}' is not a list, got {type(value)}"

            if len(value) != 3:
                return False, None, f"Value for key '{key}' has {len(value)} elements, expected 3"

            if not isinstance(value[0], str):
                return False, None, f"Element 1 for key '{key}' is not a string"

            if len(value[0].strip()) < 10:
                return False, None, f"Element 1 for key '{key}' is too short: '{value[0]}'"

            if not isinstance(value[1], list):
                return False, None, f"Element 2 for key '{key}' is not a list"

            for idx, sid in enumerate(value[1]):
                if not isinstance(sid, int):
                    return False, None, (
                        f"Sentence ID at index {idx} for key '{key}' is not an integer: {sid}"
                    )

            if not isinstance(value[2], str):
                return False, None, f"Element 3 for key '{key}' is not a string"

            if value[2] not in valid_labels:
                return False, None, (
                    f"Element 3 for key '{key}' has invalid label: '{value[2]}'. "
                    f"Valid labels: {valid_labels}"
                )

        return True, data, "Valid"

    except Exception as e:
        return False, None, f"Unexpected error: {str(e)}"


def axis_text_is_valid(axis_result: Any, inc_exc: str) -> bool:
    """
    判断 axis_result 是否是合法的 inclusion / exclusion 判断。

    axis_result 可以是：
    1. dict：已经 json.loads 后的结果；
    2. str：模型输出的 JSON 字符串；
    3. 其他：直接视为非法。
    """
    if axis_result is None:
        return False

    if isinstance(axis_result, dict):
        response_text = json.dumps(axis_result, ensure_ascii=False)
    elif isinstance(axis_result, str):
        response_text = axis_result
    else:
        return False

    ok, _, _ = validate_response_format(response_text, inc_exc)
    return ok


def pair_result_is_valid(pair_result: Any) -> bool:
    if not isinstance(pair_result, dict):
        return False

    return (
        axis_text_is_valid(pair_result.get("inclusion"), "inclusion")
        and axis_text_is_valid(pair_result.get("exclusion"), "exclusion")
    )


def json_load_axis(axis_text: str) -> Dict[str, Any]:
    return json.loads(clean_json_text(axis_text))


def preview_text(text: Any, max_len: int = 200) -> str:
    if text is None:
        return "None"

    if not isinstance(text, str):
        try:
            text = json.dumps(text, ensure_ascii=False)
        except Exception:
            text = str(text)

    text = text.replace("\n", "\\n")
    if len(text) > max_len:
        text = text[:max_len] + "..."
    return text


# =============================================================================
# I/O helpers
# =============================================================================

def atomic_save_json(obj: Any, path: str):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    os.replace(tmp_path, path)


def load_json_if_exists(path: str, default):
    if os.path.exists(path):
        log(f"[Load] Loading existing JSON: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def build_output_path(results_dir: str, corpus: str, model_id: str) -> str:
    return os.path.join(results_dir, f"{model_id}-complete_{corpus}.json")


def build_failed_path(output_path: str) -> str:
    if output_path.endswith(".json"):
        return output_path[:-5] + ".failed_pairs.jsonl"
    return output_path + ".failed_pairs.jsonl"


# =============================================================================
# Data preparation
# =============================================================================

def build_patient_text(raw_patient: str) -> str:
    sents = sent_tokenize(raw_patient)
    sents.append(
        "The patient will provide informed consent, and will comply with the trial protocol without any practical issues."
    )
    sents = [f"{idx}. {sent}" for idx, sent in enumerate(sents)]
    return "\n".join(sents)


def get_trials_from_instance(instance: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    保持原始逻辑：instance["0"] + instance["1"] + instance["2"]。
    同时按 NCTID 去重，避免同一个 patient 下重复 trial 重复生成、保存时互相覆盖。
    """
    trials = instance.get("0", []) + instance.get("1", []) + instance.get("2", [])

    seen = set()
    unique_trials = []
    duplicate_count = 0

    for trial in trials:
        trial_id = str(trial["NCTID"])
        if trial_id in seen:
            duplicate_count += 1
            continue
        seen.add(trial_id)
        unique_trials.append(trial)

    if duplicate_count > 0:
        log(f"[Dedup] Removed {duplicate_count} duplicate trials for one patient.")

    return unique_trials


def build_pair_inputs(
    dataset: List[Dict[str, Any]],
    output: Dict[str, Any],
    tokenizer,
    print_every_patient: int = 10,
) -> List[Dict[str, Any]]:
    """Flatten a corpus into pending patient-trial pairs for CFR generation."""
    all_pairs = []

    total_patients = len(dataset)
    total_pairs = 0
    skipped_valid_pairs = 0
    cleaned_invalid_pairs = 0
    new_pending_pairs = 0

    per_patient_pair_counts = []

    start_time = time.time()

    for patient_idx, instance in enumerate(tqdm(dataset, desc="Building global pair queue")):
        patient_id = str(instance["patient_id"])
        patient = build_patient_text(instance["patient"])

        if patient_id not in output:
            output[patient_id] = {}

        trials = get_trials_from_instance(instance)
        per_patient_pair_counts.append(len(trials))

        patient_pending = 0
        patient_skipped = 0
        patient_cleaned = 0

        for trial in trials:
            trial_id = str(trial["NCTID"])
            total_pairs += 1

            existing_result = output.get(patient_id, {}).get(trial_id)

            if pair_result_is_valid(existing_result):
                skipped_valid_pairs += 1
                patient_skipped += 1
                continue

            if trial_id in output.get(patient_id, {}):
                del output[patient_id][trial_id]
                cleaned_invalid_pairs += 1
                patient_cleaned += 1

            inclusion_system_prompt, inclusion_user_prompt = get_matching_prompt(
                trial,
                "inclusion",
                patient,
            )
            exclusion_system_prompt, exclusion_user_prompt = get_matching_prompt(
                trial,
                "exclusion",
                patient,
            )

            inclusion_messages = [
                {"role": "system", "content": inclusion_system_prompt},
                {"role": "user", "content": inclusion_user_prompt},
            ]
            exclusion_messages = [
                {"role": "system", "content": exclusion_system_prompt},
                {"role": "user", "content": exclusion_user_prompt},
            ]

            inclusion_input = tokenizer.apply_chat_template(
                inclusion_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            exclusion_input = tokenizer.apply_chat_template(
                exclusion_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            all_pairs.append(
                {
                    "patient_idx": patient_idx,
                    "patient_id": patient_id,
                    "trial_id": trial_id,
                    "inclusion_input": inclusion_input,
                    "exclusion_input": exclusion_input,
                    "inclusion_result": None,
                    "exclusion_result": None,
                    "last_inclusion_error": None,
                    "last_exclusion_error": None,
                }
            )

            patient_pending += 1
            new_pending_pairs += 1

        if (
            print_every_patient > 0
            and ((patient_idx + 1) % print_every_patient == 0 or patient_idx + 1 == total_patients)
        ):
            elapsed = time.time() - start_time
            log(
                f"[Queue] patients={patient_idx + 1}/{total_patients}, "
                f"latest_patient={patient_id}, "
                f"latest_trials={len(trials)}, "
                f"latest_pending={patient_pending}, "
                f"latest_skipped={patient_skipped}, "
                f"latest_cleaned={patient_cleaned}, "
                f"total_pairs={total_pairs}, "
                f"pending_pairs={new_pending_pairs}, "
                f"skipped_valid_pairs={skipped_valid_pairs}, "
                f"cleaned_invalid_pairs={cleaned_invalid_pairs}, "
                f"elapsed={format_seconds(elapsed)}"
            )

    avg_trials = sum(per_patient_pair_counts) / len(per_patient_pair_counts) if per_patient_pair_counts else 0
    max_trials = max(per_patient_pair_counts) if per_patient_pair_counts else 0
    min_trials = min(per_patient_pair_counts) if per_patient_pair_counts else 0

    log(
        f"[Queue Summary] patients={total_patients}, "
        f"total_pairs={total_pairs}, "
        f"pending_pairs={len(all_pairs)}, "
        f"skipped_valid_pairs={skipped_valid_pairs}, "
        f"cleaned_invalid_pairs={cleaned_invalid_pairs}, "
        f"avg_trials_per_patient={avg_trials:.2f}, "
        f"min_trials={min_trials}, "
        f"max_trials={max_trials}"
    )

    return all_pairs


# =============================================================================
# Generation
# =============================================================================

def batched_generate(
    llm,
    inputs,
    sampling_params,
    batch_size,
    stage_name: str = "",
    corpus_pbar=None,
):
    """
    按批次调用 vLLM 生成，返回与 inputs 等长的 outputs 列表。
    corpus_pbar 用于更新当前数据集所有 pending pair 的总进度。
    """
    all_outputs = []
    total = len(inputs)
    total_batches = (total - 1) // batch_size + 1 if total > 0 else 0
    temperature = getattr(sampling_params, "temperature", None)
    max_tokens = getattr(sampling_params, "max_tokens", None)

    log(
        f"[Generate Start] stage={stage_name}, total_inputs={total}, "
        f"batch_size={batch_size}, total_batches={total_batches}, "
        f"temperature={temperature}, max_tokens={max_tokens}"
    )

    start_time = time.time()

    for i in range(0, len(inputs), batch_size):
        batch_start_time = time.time()
        batch_idx = i // batch_size + 1
        batch = inputs[i:i + batch_size]

        log(
            f"[Batch Start] stage={stage_name}, "
            f"batch={batch_idx}/{total_batches}, "
            f"batch_size={len(batch)}, "
            f"global_range=[{i}, {i + len(batch) - 1}]"
        )

        outputs = llm.generate(batch, sampling_params)

        batch_elapsed = time.time() - batch_start_time
        total_elapsed = time.time() - start_time
        done = min(i + len(batch), total)
        speed = done / total_elapsed if total_elapsed > 0 else 0.0

        remaining = total - done
        eta = remaining / speed if speed > 0 else 0.0

        log(
            f"[Batch Done] stage={stage_name}, "
            f"batch={batch_idx}/{total_batches}, "
            f"done={done}/{total} ({percent(done, total)}), "
            f"batch_elapsed={format_seconds(batch_elapsed)}, "
            f"total_elapsed={format_seconds(total_elapsed)}, "
            f"eta={format_seconds(eta)}"
        )

        all_outputs.extend(outputs)

        if corpus_pbar is not None:
            corpus_pbar.update(len(batch))
            corpus_pbar.set_postfix(
                {
                    "stage": stage_name,
                    "batch": f"{batch_idx}/{total_batches}",
                    "temp": temperature,
                    "eta": format_seconds(eta),
                }
            )

    elapsed = time.time() - start_time
    log(
        f"[Generate Done] stage={stage_name}, "
        f"outputs={len(all_outputs)}, "
        f"elapsed={format_seconds(elapsed)}"
    )

    return all_outputs


def parse_outputs(outputs, inc_exc, print_fail_examples: int = 20):
    """
    从 vLLM outputs 中提取并验证 answer_content。

    返回:
        results        : list[str]，每条对应 answer_content；失败则为空字符串
        failed_indices : list[int]，未通过验证的局部下标
        error_msgs     : list[str]，错误信息
        error_counter  : dict[str, int]，错误类型计数
    """
    results = []
    failed_indices = []
    error_msgs = []
    error_counter = defaultdict(int)

    for i, output in enumerate(outputs):
        try:
            raw_text = output.outputs[0].text
        except Exception as e:
            raw_text = ""
            err = f"Cannot read output text: {repr(e)}"
            results.append("")
            failed_indices.append(i)
            error_msgs.append(err)
            error_counter[err] += 1
            continue

        answer_content = extract_answer_content(raw_text)
        is_valid, _, err = validate_response_format(answer_content, inc_exc)

        if is_valid:
            results.append(answer_content)
        else:
            results.append("")
            failed_indices.append(i)
            error_msgs.append(err)
            error_counter[err] += 1

            if len(failed_indices) <= print_fail_examples:
                log(
                    f"[Validation FAIL] axis={inc_exc}, local_index={i}, "
                    f"error={err}, raw_preview={preview_text(raw_text, 180)}, "
                    f"answer_preview={preview_text(answer_content, 180)}"
                )

    if failed_indices:
        log(
            f"[Validation Summary] axis={inc_exc}, "
            f"total={len(outputs)}, failed={len(failed_indices)}, "
            f"failed_ratio={percent(len(failed_indices), len(outputs))}"
        )
        for err, cnt in sorted(error_counter.items(), key=lambda x: -x[1])[:20]:
            log(f"[Validation Error Count] axis={inc_exc}, count={cnt}, error={err}")
    else:
        log(f"[Validation Summary] axis={inc_exc}, total={len(outputs)}, failed=0")

    return results, failed_indices, error_msgs, dict(error_counter)


def generate_axis_for_pairs(
    llm,
    pairs: List[Dict[str, Any]],
    axis_name: str,
    sampling_params,
    batch_size: int,
    pass_name: str,
    corpus_pbar=None,
):
    """
    对 pairs 中的某个轴全局 batch 生成。

    axis_name:
        "inclusion" or "exclusion"

    注意：
    - 如果某 pair 的该 axis 本来已经有合法结果，本次生成失败时不会覆盖旧合法结果；
    - 本函数只更新 pair 内部的 axis_result 和 last_axis_error；
    - 是否写入 output 由 collect_success_and_failed_pairs 负责。
    """
    assert axis_name in {"inclusion", "exclusion"}

    if not pairs:
        log(f"[{pass_name}][{axis_name}] No pairs to generate.")
        return {
            "axis": axis_name,
            "total": 0,
            "valid": 0,
            "failed": 0,
            "error_counter": {},
        }

    input_key = f"{axis_name}_input"
    result_key = f"{axis_name}_result"
    error_key = f"last_{axis_name}_error"

    log(
        f"[{pass_name}][{axis_name}] Global generation begins: "
        f"pairs={len(pairs)}, batch_size={batch_size}, "
        f"temperature={getattr(sampling_params, 'temperature', None)}"
    )

    start_time = time.time()

    inputs = [p[input_key] for p in pairs]
    outputs = batched_generate(
        llm,
        inputs,
        sampling_params,
        batch_size,
        stage_name=f"{pass_name}-{axis_name}",
        corpus_pbar=corpus_pbar,
    )

    axis_results, failed_indices, error_msgs, error_counter = parse_outputs(
        outputs,
        axis_name,
    )

    failed_set = set(failed_indices)
    local_error_map = {idx: err for idx, err in zip(failed_indices, error_msgs)}

    valid_count = 0
    failed_count = 0
    preserved_valid_count = 0

    for idx, result_text in enumerate(axis_results):
        pair = pairs[idx]

        if idx in failed_set:
            failed_count += 1
            pair[error_key] = local_error_map.get(idx, "Unknown error")

            # 如果该 axis 之前已经合法，不覆盖。
            if axis_text_is_valid(pair.get(result_key), axis_name):
                preserved_valid_count += 1
            else:
                pair[result_key] = ""
        else:
            pair[result_key] = result_text
            pair[error_key] = None
            valid_count += 1

    elapsed = time.time() - start_time

    log(
        f"[{pass_name}][{axis_name}] Generation done: "
        f"total={len(pairs)}, "
        f"new_valid={valid_count}, "
        f"failed={failed_count}, "
        f"preserved_previous_valid={preserved_valid_count}, "
        f"new_valid_ratio={percent(valid_count, len(pairs))}, "
        f"elapsed={format_seconds(elapsed)}"
    )

    return {
        "axis": axis_name,
        "total": len(pairs),
        "valid": valid_count,
        "failed": failed_count,
        "preserved_previous_valid": preserved_valid_count,
        "error_counter": error_counter,
    }


# =============================================================================
# Collect/save success and failed pairs
# =============================================================================

def collect_success_and_failed_pairs(
    pairs: List[Dict[str, Any]],
    output: Dict[str, Any],
    output_path: str,
    save_every_pair: int,
    success_since_save: int,
    total_new_success: int,
    pass_name: str,
    print_every_collect: int = 1000,
) -> Tuple[List[Dict[str, Any]], int, int, Dict[str, int]]:
    """
    检查 pair 是否 inclusion/exclusion 都成功。
    成功 pair 写入 output；失败 pair 留待下一轮 retry。
    每累计 save_every_pair 个成功 pair 落盘一次。
    """
    failed_pairs = []

    pass_success = 0
    pass_failed = 0
    inc_only_failed = 0
    exc_only_failed = 0
    both_failed = 0

    start_time = time.time()

    for idx, pair in enumerate(pairs):
        patient_id = pair["patient_id"]
        trial_id = pair["trial_id"]

        inc_ok = axis_text_is_valid(pair.get("inclusion_result"), "inclusion")
        exc_ok = axis_text_is_valid(pair.get("exclusion_result"), "exclusion")

        if inc_ok and exc_ok:
            if patient_id not in output:
                output[patient_id] = {}

            output[patient_id][trial_id] = {
                "inclusion": json_load_axis(pair["inclusion_result"]),
                "exclusion": json_load_axis(pair["exclusion_result"]),
            }

            pass_success += 1
            success_since_save += 1
            total_new_success += 1

            if save_every_pair > 0 and success_since_save >= save_every_pair:
                atomic_save_json(output, output_path)
                log(
                    f"[Save] path={output_path}, "
                    f"new_success_since_last_save={success_since_save}, "
                    f"total_new_success={total_new_success}, "
                    f"pass_success={pass_success}, "
                    f"processed_in_collect={idx + 1}/{len(pairs)}"
                )
                success_since_save = 0

        else:
            pass_failed += 1
            failed_pairs.append(pair)

            if (not inc_ok) and (not exc_ok):
                both_failed += 1
            elif not inc_ok:
                inc_only_failed += 1
            elif not exc_ok:
                exc_only_failed += 1

        if (
            print_every_collect > 0
            and ((idx + 1) % print_every_collect == 0 or idx + 1 == len(pairs))
        ):
            elapsed = time.time() - start_time
            log(
                f"[Collect Status] pass={pass_name}, "
                f"processed={idx + 1}/{len(pairs)} ({percent(idx + 1, len(pairs))}), "
                f"pass_success={pass_success}, "
                f"pass_failed={pass_failed}, "
                f"success_ratio={percent(pass_success, idx + 1)}, "
                f"elapsed={format_seconds(elapsed)}"
            )

    stats = {
        "pass_total": len(pairs),
        "pass_success": pass_success,
        "pass_failed": pass_failed,
        "inc_only_failed": inc_only_failed,
        "exc_only_failed": exc_only_failed,
        "both_failed": both_failed,
    }

    log(
        f"[Collect Summary] pass={pass_name}, "
        f"total={len(pairs)}, "
        f"success={pass_success}, "
        f"failed={pass_failed}, "
        f"success_ratio={percent(pass_success, len(pairs))}, "
        f"failed_ratio={percent(pass_failed, len(pairs))}, "
        f"inc_only_failed={inc_only_failed}, "
        f"exc_only_failed={exc_only_failed}, "
        f"both_failed={both_failed}"
    )

    return failed_pairs, success_since_save, total_new_success, stats


def save_failed_pairs(
    failed_pairs: List[Dict[str, Any]],
    failed_path: str,
    corpus: str,
):
    with open(failed_path, "w", encoding="utf-8") as f:
        for pair in failed_pairs:
            inc_ok = axis_text_is_valid(pair.get("inclusion_result"), "inclusion")
            exc_ok = axis_text_is_valid(pair.get("exclusion_result"), "exclusion")

            record = {
                "corpus": corpus,
                "patient_idx": pair.get("patient_idx"),
                "patient_id": pair["patient_id"],
                "trial_id": pair["trial_id"],
                "inclusion_valid": inc_ok,
                "exclusion_valid": exc_ok,
                "last_inclusion_error": pair.get("last_inclusion_error"),
                "last_exclusion_error": pair.get("last_exclusion_error"),
                "inclusion_preview": preview_text(pair.get("inclusion_result"), 300),
                "exclusion_preview": preview_text(pair.get("exclusion_result"), 300),
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    log(f"[Failed Save] Saved failed pair list to: {failed_path}")


def make_retry_sampling_params(sampling_params, retry: int):
    retry_sampling_params = copy.copy(sampling_params)
    base_temperature = float(getattr(sampling_params, "temperature", 0.0) or 0.0)
    retry_sampling_params.temperature = base_temperature + 0.2 * retry
    return retry_sampling_params


# =============================================================================
# Main corpus logic
# =============================================================================

def run_global_matching_for_corpus(
    corpus: str,
    dataset_dir: str,
    results_dir: str,
    model_id: str,
    llm,
    tokenizer,
    sampling_params,
    global_batch_size: int,
    retry_batch_size: int,
    save_every_pair: int,
    max_retries: int,
    print_every_patient: int,
    print_every_collect: int,
):
    corpus_start_time = time.time()

    log("=" * 100)
    log(f"[Corpus Start] corpus={corpus}")

    dataset_path = os.path.join(dataset_dir, corpus, "retrieved_trials.json")
    output_path = build_output_path(results_dir, corpus, model_id)
    failed_path = build_failed_path(output_path)

    log(f"[Paths] dataset_path={dataset_path}")
    log(f"[Paths] output_path={output_path}")
    log(f"[Paths] failed_path={failed_path}")

    dataset = load_json_if_exists(dataset_path, default=None)
    if dataset is None:
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    output = load_json_if_exists(output_path, default={})

    log(
        f"[Corpus Loaded] corpus={corpus}, "
        f"instances={len(dataset)}, "
        f"existing_output_patients={len(output)}"
    )

    pairs = build_pair_inputs(
        dataset=dataset,
        output=output,
        tokenizer=tokenizer,
        print_every_patient=print_every_patient,
    )

    atomic_save_json(output, output_path)
    log(f"[Initial Save] Saved cleaned existing output to: {output_path}")

    if not pairs:
        log(f"[Corpus Done] corpus={corpus}, no pending pairs.")
        return

    success_since_save = 0
    total_new_success = 0
    initial_pending = len(pairs)

    # -------------------------------------------------------------------------
    # Initial full pass
    # -------------------------------------------------------------------------
    log(
        f"[Initial Pass Start] corpus={corpus}, "
        f"pending_pairs={len(pairs)}, "
        f"global_batch_size={global_batch_size}, "
        f"temperature={getattr(sampling_params, 'temperature', None)}"
    )

    with tqdm(
        total=len(pairs) * 2,
        desc=f"{corpus} all pairs",
        unit="pair-step",
        dynamic_ncols=True,
        leave=True,
    ) as corpus_pbar:

        inclusion_stats = generate_axis_for_pairs(
            llm=llm,
            pairs=pairs,
            axis_name="inclusion",
            sampling_params=sampling_params,
            batch_size=global_batch_size,
            pass_name=f"{corpus}-initial",
            corpus_pbar=corpus_pbar,
        )

        exclusion_stats = generate_axis_for_pairs(
            llm=llm,
            pairs=pairs,
            axis_name="exclusion",
            sampling_params=sampling_params,
            batch_size=global_batch_size,
            pass_name=f"{corpus}-initial",
            corpus_pbar=corpus_pbar,
        )

    failed_pairs, success_since_save, total_new_success, collect_stats = collect_success_and_failed_pairs(
        pairs=pairs,
        output=output,
        output_path=output_path,
        save_every_pair=save_every_pair,
        success_since_save=success_since_save,
        total_new_success=total_new_success,
        pass_name=f"{corpus}-initial",
        print_every_collect=print_every_collect,
    )

    log(
        f"[Initial Pass Summary] corpus={corpus}, "
        f"initial_pending={initial_pending}, "
        f"new_success={collect_stats['pass_success']}, "
        f"failed={len(failed_pairs)}, "
        f"success_ratio={percent(collect_stats['pass_success'], initial_pending)}, "
        f"failed_ratio={percent(len(failed_pairs), initial_pending)}, "
        f"inclusion_failed={inclusion_stats['failed']}, "
        f"exclusion_failed={exclusion_stats['failed']}"
    )

    # -------------------------------------------------------------------------
    # Retry passes
    # -------------------------------------------------------------------------
    for retry in range(1, max_retries + 1):
        if not failed_pairs:
            log(f"[Retry Skip] corpus={corpus}, all pairs succeeded before retry={retry}.")
            break

        retry_sampling_params = make_retry_sampling_params(sampling_params, retry)

        log(
            f"[Retry Start] corpus={corpus}, retry={retry}/{max_retries}, "
            f"failed_pairs_before_retry={len(failed_pairs)}, "
            f"retry_batch_size={retry_batch_size}, "
            f"temperature={retry_sampling_params.temperature:.2f}"
        )

        retry_start_time = time.time()

        inclusion_stats = generate_axis_for_pairs(
            llm=llm,
            pairs=failed_pairs,
            axis_name="inclusion",
            sampling_params=retry_sampling_params,
            batch_size=retry_batch_size,
            pass_name=f"{corpus}-retry{retry}",
            corpus_pbar=None,
        )

        exclusion_stats = generate_axis_for_pairs(
            llm=llm,
            pairs=failed_pairs,
            axis_name="exclusion",
            sampling_params=retry_sampling_params,
            batch_size=retry_batch_size,
            pass_name=f"{corpus}-retry{retry}",
            corpus_pbar=None,
        )

        retry_input_count = len(failed_pairs)

        failed_pairs, success_since_save, total_new_success, collect_stats = collect_success_and_failed_pairs(
            pairs=failed_pairs,
            output=output,
            output_path=output_path,
            save_every_pair=save_every_pair,
            success_since_save=success_since_save,
            total_new_success=total_new_success,
            pass_name=f"{corpus}-retry{retry}",
            print_every_collect=print_every_collect,
        )

        retry_elapsed = time.time() - retry_start_time

        log(
            f"[Retry Summary] corpus={corpus}, retry={retry}/{max_retries}, "
            f"retry_input_pairs={retry_input_count}, "
            f"new_success_this_retry={collect_stats['pass_success']}, "
            f"remaining_failed={len(failed_pairs)}, "
            f"success_ratio_this_retry={percent(collect_stats['pass_success'], retry_input_count)}, "
            f"remaining_failed_ratio_vs_initial={percent(len(failed_pairs), initial_pending)}, "
            f"inclusion_failed_this_generation={inclusion_stats['failed']}, "
            f"exclusion_failed_this_generation={exclusion_stats['failed']}, "
            f"temperature={retry_sampling_params.temperature:.2f}, "
            f"elapsed={format_seconds(retry_elapsed)}"
        )

    # 最后无论是否达到 save_every_pair，都保存一次。
    atomic_save_json(output, output_path)
    log(f"[Final Save] Saved final output to: {output_path}")

    if failed_pairs:
        save_failed_pairs(failed_pairs, failed_path, corpus)
        log(
            f"[Corpus Warning] corpus={corpus}, "
            f"remaining_failed_pairs={len(failed_pairs)} after max_retries={max_retries}, "
            f"failed_ratio_vs_initial_pending={percent(len(failed_pairs), initial_pending)}"
        )
    else:
        # 清理旧 failed 文件，避免误读。
        if os.path.exists(failed_path):
            os.remove(failed_path)
            log(f"[Failed Clean] Removed stale failed file: {failed_path}")

    corpus_elapsed = time.time() - corpus_start_time

    log(
        f"[Corpus Done] corpus={corpus}, "
        f"initial_pending={initial_pending}, "
        f"total_new_success={total_new_success}, "
        f"final_remaining_failed={len(failed_pairs)}, "
        f"final_success_ratio={percent(total_new_success, initial_pending)}, "
        f"elapsed={format_seconds(corpus_elapsed)}"
    )
    log("=" * 100)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("corpus1")
    parser.add_argument("corpus2")
    parser.add_argument("corpus3")
    parser.add_argument("model_id")
    parser.add_argument("model_path")
    parser.add_argument("number_of_gpu", type=int)
    parser.add_argument("global_batch_size", type=int)

    parser.add_argument(
        "--results-dir",
        default=os.path.join(REPO_ROOT, "results", "cfr"),
    )
    parser.add_argument(
        "--dataset-dir",
        default=os.path.join(REPO_ROOT, "dataset"),
        help="Directory containing <corpus>/retrieved_trials.json.",
    )
    parser.add_argument(
        "--save-every-pair",
        type=int,
        default=100,
        help="每累计多少个成功 pair 保存一次。",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--retry-batch-size",
        type=int,
        default=None,
        help="失败 pair 重试时的 batch size。默认 global_batch_size * 2。",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=16384,
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8192,
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
    )
    parser.add_argument(
        "--print-every-patient",
        type=int,
        default=10,
        help="构造全局 pair 队列时，每多少个 patient 打印一次状态。",
    )
    parser.add_argument(
        "--print-every-collect",
        type=int,
        default=1000,
        help="collect 成功/失败 pair 时，每多少个 pair 打印一次状态。",
    )
    parser.add_argument(
        "--disable-log-stats",
        action="store_true",
        help="传给 vLLM 的 disable_log_stats。",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    script_start_time = time.time()

    retry_batch_size = args.retry_batch_size
    if retry_batch_size is None:
        retry_batch_size = args.global_batch_size * 2

    log("[Script Start]")
    log(f"[Args] corpora={[args.corpus1, args.corpus2, args.corpus3]}")
    log(f"[Args] model_id={args.model_id}")
    log(f"[Args] model_path={args.model_path}")
    log(f"[Args] number_of_gpu={args.number_of_gpu}")
    log(f"[Args] global_batch_size={args.global_batch_size}")
    log(f"[Args] retry_batch_size={retry_batch_size}")
    log(f"[Args] save_every_pair={args.save_every_pair}")
    log(f"[Args] max_retries={args.max_retries}")
    log(f"[Args] max_model_len={args.max_model_len}")
    log(f"[Args] max_tokens={args.max_tokens}")
    log(f"[Args] gpu_memory_utilization={args.gpu_memory_utilization}")
    log(f"[Args] results_dir={args.results_dir}")
    log(f"[Args] dataset_dir={args.dataset_dir}")

    try:
        log("[Model Load Start] Initializing vLLM LLM...")

        llm = LLM(
            model=args.model_path,
            tensor_parallel_size=args.number_of_gpu,
            dtype="bfloat16",
            max_model_len=args.max_model_len,
            trust_remote_code=True,
            gpu_memory_utilization=args.gpu_memory_utilization,
            disable_log_stats=args.disable_log_stats,
        )

        log("[Model Load Done] vLLM LLM initialized.")

        log("[Tokenizer Load Start]")
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        log("[Tokenizer Load Done]")

        sampling_params = SamplingParams(
            max_tokens=args.max_tokens,
            temperature=0,
        )

        log(
            f"[Sampling Params] initial_temperature={sampling_params.temperature}, "
            f"max_tokens={sampling_params.max_tokens}"
        )

        for corpus in [args.corpus1, args.corpus2, args.corpus3]:
            run_global_matching_for_corpus(
                corpus=corpus,
                dataset_dir=args.dataset_dir,
                results_dir=args.results_dir,
                model_id=args.model_id,
                llm=llm,
                tokenizer=tokenizer,
                sampling_params=sampling_params,
                global_batch_size=args.global_batch_size,
                retry_batch_size=retry_batch_size,
                save_every_pair=args.save_every_pair,
                max_retries=args.max_retries,
                print_every_patient=args.print_every_patient,
                print_every_collect=args.print_every_collect,
            )

        total_elapsed = time.time() - script_start_time
        log(f"[Script Done] elapsed={format_seconds(total_elapsed)}")

    except Exception as e:
        log("[Fatal Error] Script crashed.")
        log(f"[Fatal Error] {repr(e)}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
