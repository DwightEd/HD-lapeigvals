"""RAGTruth dataset loader for lapeigvals spectral feature experiments.

Loads RAGTruth data (response.jsonl + source_info.jsonl) and returns
prompt/response text pairs with binary labels for hallucination detection.

Label convention (aligned with lapeigvals):
  - 0 = truthful / correct   (RAGTruth: labels == [])
  - 1 = hallucinated / incorrect  (RAGTruth: labels contains span annotations)

Reference: ICR_Probe/ragtruth_loader.py
"""

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDE_QUALITY = {"incorrect_refusal", "truncated"}


def _load_source_info(data_dir: str) -> dict[str, dict[str, Any]]:
    """Load source_info.jsonl into a dict keyed by source_id."""
    source_map = {}
    source_file = os.path.join(data_dir, "source_info.jsonl")
    with open(source_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            source_id = item.get("source_id")
            if source_id is not None:
                source_map[str(source_id)] = item
    logger.info(f"Loaded {len(source_map)} source entries from {source_file}")
    return source_map


def _build_prompt_text(source_info: dict[str, Any]) -> str:
    """Extract prompt text from source_info entry."""
    prompt = source_info.get("prompt", "")
    if not prompt:
        task_type = source_info.get("task_type", "")
        source_data = source_info.get("source_info", "")
        if task_type == "QA" and isinstance(source_data, dict):
            question = source_data.get("question", "")
            passages = source_data.get("passages", "")
            if isinstance(passages, list):
                passages = "\n\n".join(str(p) for p in passages)
            prompt = f"Q: {question}\nContext: {passages}"
        elif task_type == "Summary":
            text = source_data if isinstance(source_data, str) else str(source_data)
            prompt = f"Summarize: {text}"
        elif task_type == "Data2txt" and isinstance(source_data, dict):
            prompt = f"Describe: {json.dumps(source_data, ensure_ascii=False)}"
        else:
            prompt = str(source_data) if source_data else ""
    return prompt.strip()


def _get_label(item: dict[str, Any]) -> int:
    """Determine binary label. Returns 0=truthful, 1=hallucinated (lapeigvals convention)."""
    labels = item.get("labels", [])
    if not labels:
        return 0  # truthful → correct
    return 1  # hallucinated → incorrect


def load_ragtruth_data(
    data_dir: str,
    model_filter: list[str],
    task_types: list[str] | None = None,
    split_filter: str | None = None,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Load RAGTruth data with filtering.

    Args:
        data_dir: Path to directory containing response.jsonl and source_info.jsonl.
        model_filter: Only include responses from these models (partial match).
        task_types: Only include these task types (None = all).
        split_filter: Only include this split ("train" / "test" / None for all).

    Returns:
        samples: List of dicts with keys: prompt_text, response_text, task_type, source_id.
        labels: List of int labels (0=truthful, 1=hallucinated).
    """
    source_map = _load_source_info(data_dir)
    response_file = os.path.join(data_dir, "response.jsonl")

    task_type_set = set(task_types) if task_types else None
    samples: list[dict[str, Any]] = []
    labels: list[int] = []

    with open(response_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)

            # Split filter
            if split_filter and item.get("split", "") != split_filter:
                continue

            # Quality filter
            if item.get("quality", "good") in DEFAULT_EXCLUDE_QUALITY:
                continue

            # Model filter
            item_model = item.get("model", "")
            if not any(mf.lower() in item_model.lower() for mf in model_filter):
                continue

            # Source info lookup
            source_id = str(item.get("source_id", ""))
            source_info = source_map.get(source_id)
            if source_info is None:
                continue

            # Task type filter
            task_type = source_info.get("task_type", "QA")
            if task_type_set and task_type not in task_type_set:
                continue

            prompt_text = _build_prompt_text(source_info)
            response_text = item.get("response", "")

            samples.append({
                "prompt_text": prompt_text,
                "response_text": response_text,
                "task_type": task_type,
                "source_id": source_id,
            })
            labels.append(_get_label(item))

    logger.info(
        f"Loaded {len(samples)} samples from RAGTruth "
        f"(truthful={labels.count(0)}, hallucinated={labels.count(1)}, "
        f"split={split_filter}, task_types={task_types})"
    )
    return samples, labels


def load_ragtruth_splits(
    data_dir: str,
    model_filter: list[str],
    task_types: list[str] | None = None,
) -> tuple[list[dict], list[int], list[dict], list[int], dict]:
    """Load RAGTruth with built-in train/test splits.

    Returns:
        (train_samples, train_labels, test_samples, test_labels, stats)
    """
    train_samples, train_labels = load_ragtruth_data(
        data_dir, model_filter, task_types, split_filter="train"
    )
    test_samples, test_labels = load_ragtruth_data(
        data_dir, model_filter, task_types, split_filter="test"
    )

    stats = {
        "dataset": "RAGTruth",
        "model_filter": model_filter,
        "task_types": task_types,
        "train_samples": len(train_samples),
        "test_samples": len(test_samples),
        "train_truthful": train_labels.count(0),
        "train_hallucinated": train_labels.count(1),
        "test_truthful": test_labels.count(0),
        "test_hallucinated": test_labels.count(1),
    }
    logger.info(f"RAGTruth splits: train={len(train_samples)}, test={len(test_samples)}")
    return train_samples, train_labels, test_samples, test_labels, stats
