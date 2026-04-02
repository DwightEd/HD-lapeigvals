"""End-to-end RAGTruth experiment using lapeigvals spectral features.

Loads RAGTruth llama-2-7b-chat data, extracts attention spectral features
via teacher-forcing on a target model (e.g., Qwen3-8B, Llama3.1-8B-Instruct),
trains logistic regression probes, and reports AUROC.

Now also records 6 profiling metrics for rebuttal comparison:
  Trainable Params, Training Time, Per-sample Inference,
  Total FLOPs (estimated), GPU Peak Memory, GPU Utilization.
Output: profiling_summary.json + profiling_detailed.json alongside auroc_summary.json.

Usage:
    python scripts/ragtruth/run_ragtruth_experiment.py \
        --model_name /path/to/model \
        --task_types QA \
        --output_dir ./ragtruth_results/model_QA
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import gc
import torch
from tqdm import tqdm

# Ensure project root is on path for imports
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from hallucinations.features.attn_feats import (
    get_attn_eigvals_per_head_topk,
    get_attn_log_det,
    get_laplacian_eigvals_per_head_topk,
)
from hallucinations.probe_models.lr import train_logistic_regression

from ragtruth_data import load_ragtruth_splits
from teacher_forcing import extract_attention_diags, tokenize_prompt_response
from lapeigvals_profiler import LapEigvalsProfiler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

TOP_K_EIGVALS_DEFAULT = [5, 10, 25, 50]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAGTruth spectral feature experiment")

    # Model
    parser.add_argument("--model_name", type=str, required=True, help="Local path to model")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16",
                        choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device", type=str, default="cuda:0")

    # Data
    parser.add_argument("--ragtruth_data_dir", type=str,
                        default=str(PROJECT_ROOT.parent / "data" / "RAGTruth" / "dataset"))
    parser.add_argument("--model_filter", type=str, nargs="+", default=["llama-2-7b-chat"])
    parser.add_argument("--task_types", type=str, nargs="+", default=None,
                        help="Task types to include: QA, Summary, Data2txt. Default: all.")
    parser.add_argument("--max_length", type=int, default=None,
                        help="Max token length. Default: None (no truncation).")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max samples per split for debugging (None = all)")

    # Features & Probe
    parser.add_argument("--top_k_eigvals", type=int, nargs="+", default=TOP_K_EIGVALS_DEFAULT)
    parser.add_argument("--pca_dim", type=int, default=None)
    parser.add_argument("--random_seed", type=int, default=42)

    # Cache & Output
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Dir to cache extracted diags. Default: output_dir/cache")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--skip_extraction", action="store_true",
                        help="Skip feature extraction and load from cache")

    return parser.parse_args()


def load_model(model_name: str, torch_dtype: str, device: str):
    """Load model and tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    logger.info(f"Loading model: {model_name} (dtype={torch_dtype})")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype_map[torch_dtype],
        attn_implementation="eager",
        device_map=device,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    logger.info(f"Model loaded: {model.config.num_hidden_layers} layers, "
                f"{model.config.num_attention_heads} heads")
    return model, tokenizer


# =====================================================================
# CHANGED: added profiler + phase_name parameters
# =====================================================================
def extract_all_features(
    model,
    tokenizer,
    samples: list[dict],
    labels: list[int],
    max_length: int,
    device: str,
    profiler: LapEigvalsProfiler | None = None,
    phase_name: str = "extraction",
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int]]:
    """Extract attention and Laplacian diags for all samples.

    Returns:
        (attn_diags, lap_diags, valid_labels) — only for successfully processed samples.
    """
    attn_diags = []
    lap_diags = []
    valid_labels = []
    skipped = 0

    if profiler:
        profiler.begin_phase(phase_name)

    for i, sample in enumerate(tqdm(samples, desc=f"Extracting [{phase_name}]")):
        result = tokenize_prompt_response(
            tokenizer, sample["prompt_text"], sample["response_text"], max_length
        )
        if result is None:
            skipped += 1
            if profiler:
                profiler.record_skip()
            continue

        input_ids, prompt_len = result
        seq_len = input_ids.shape[1]

        # CHANGED: profiler per-sample begin
        if profiler:
            profiler.begin_sample(seq_len=seq_len)

        try:
            attn_diag, lap_diag = extract_attention_diags(model, input_ids.to(device))
            attn_diags.append(attn_diag.cpu().float())
            lap_diags.append(lap_diag.cpu().float())
            valid_labels.append(labels[i])
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.warning(f"OOM on sample {i} (seq_len={seq_len}), skipping")
                gc.collect()
                torch.cuda.empty_cache()
                skipped += 1
                if profiler:
                    profiler.record_skip()
                continue
            raise

        # CHANGED: profiler per-sample end
        if profiler:
            profiler.end_sample(seq_len=seq_len)

        # Cleanup after every sample to prevent OOM on next
        torch.cuda.empty_cache()

    # CHANGED: profiler phase end
    if profiler:
        profiler.end_phase()

    logger.info(f"Extracted features for {len(attn_diags)} samples, skipped {skipped}")
    return attn_diags, lap_diags, valid_labels


def train_and_evaluate(
    attn_diags: list[torch.Tensor],
    lap_diags: list[torch.Tensor],
    labels: torch.Tensor,
    split: dict[str, torch.Tensor],
    top_k_eigvals: list[int],
    pca_dim: int | None,
    random_seed: int,
) -> dict:
    """Train LR probes on spectral features and compute AUROC."""
    # Filter top_k to valid range
    min_seq = min(d.size(-1) for d in attn_diags)
    valid_top_k = [k for k in top_k_eigvals if k <= min_seq]
    if len(valid_top_k) < len(top_k_eigvals):
        logger.warning(
            f"Filtered top_k from {top_k_eigvals} to {valid_top_k} "
            f"(min seq_len={min_seq})"
        )

    results = {}

    # --- Attention log-det (all layers) ---
    logger.info("Training probe: attn_log_det (all layers)")
    features = get_attn_log_det(attn_diags, layer_idx=None)
    result = train_logistic_regression(
        features, labels, split, pca_dim=pca_dim, random_seed=random_seed
    )
    results["attn_log_det_all_layers"] = result

    # --- Attention eigvals top-k (all layers) ---
    for top_k in valid_top_k:
        logger.info(f"Training probe: attn_eigvals_top{top_k} (all layers)")
        features = get_attn_eigvals_per_head_topk(attn_diags, layer_idx=None, top_k=top_k)
        result = train_logistic_regression(
            features, labels, split, pca_dim=pca_dim, random_seed=random_seed
        )
        result["metadata"]["top_eigval"] = top_k
        results[f"attn_eigvals_top{top_k}_all_layers"] = result

    # --- Laplacian eigvals top-k (all layers) ---
    for top_k in valid_top_k:
        logger.info(f"Training probe: lap_eigvals_top{top_k} (all layers)")
        features = get_laplacian_eigvals_per_head_topk(lap_diags, layer_idx=None, top_k=top_k)
        result = train_logistic_regression(
            features, labels, split, pca_dim=pca_dim, random_seed=random_seed
        )
        result["metadata"]["top_eigval"] = top_k
        results[f"lap_eigvals_top{top_k}_all_layers"] = result

    return results


def print_auroc_table(results: dict, stats: dict) -> None:
    """Print a formatted AUROC results table."""
    print("\n" + "=" * 70)
    print(f"  RAGTruth Spectral Feature Results")
    print(f"  Task types: {stats.get('task_types', 'all')}")
    print(f"  Train: {stats.get('train_samples', '?')} | Test: {stats.get('test_samples', '?')}")
    print("=" * 70)
    print(f"  {'Feature':<35} {'Train AUC':>10} {'Test AUC':>10}")
    print(f"  {'-' * 35} {'-' * 10} {'-' * 10}")

    for name, result in results.items():
        metrics = result["metrics"]
        print(f"  {name:<35} {metrics['train_auc']:>10.4f} {metrics['test_auc']:>10.4f}")

    print("=" * 70)

    # Best test AUROC
    best_name = max(results, key=lambda k: results[k]["metrics"]["test_auc"])
    best_auc = results[best_name]["metrics"]["test_auc"]
    print(f"  Best test AUROC: {best_auc:.4f} ({best_name})")
    print("=" * 70 + "\n")


def main():
    args = parse_args()

    # Setup output/cache dirs
    os.makedirs(args.output_dir, exist_ok=True)
    cache_dir = args.cache_dir or os.path.join(args.output_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, "diags_cache.pt")

    # CHANGED: initialize profiler
    profiler = LapEigvalsProfiler(device=args.device)

    # 1. Load RAGTruth data
    logger.info("Loading RAGTruth data...")
    train_samples, train_labels, test_samples, test_labels, stats = load_ragtruth_splits(
        args.ragtruth_data_dir, args.model_filter, args.task_types
    )

    # Optional: limit samples for debugging
    if args.max_samples is not None:
        train_samples = train_samples[:args.max_samples]
        train_labels = train_labels[:args.max_samples]
        test_samples = test_samples[:args.max_samples]
        test_labels = test_labels[:args.max_samples]
        stats["train_samples"] = len(train_samples)
        stats["test_samples"] = len(test_samples)
        logger.info(f"Limited to {args.max_samples} samples per split")

    print(f"\nData stats: {json.dumps(stats, indent=2)}\n")

    # 2. Extract features or load from cache
    if args.skip_extraction and os.path.exists(cache_file):
        logger.info(f"Loading cached features from {cache_file}")
        cached = torch.load(cache_file, weights_only=False)
        all_attn_diags = cached["attn_diags"]
        all_lap_diags = cached["lap_diags"]
        all_labels = cached["labels"]
        split = cached["split"]
        logger.info(
            f"Loaded {len(all_attn_diags)} cached samples "
            f"(train={split['train_idx'].shape[0]}, test={split['test_idx'].shape[0]})"
        )
    else:
        # Load model
        model, tokenizer = load_model(args.model_name, args.torch_dtype, args.device)

        # CHANGED: record model config for FLOPs estimation
        profiler.set_model_config(model)

        # Extract features for train set
        logger.info("Extracting features for train set...")
        train_attn_diags, train_lap_diags, valid_train_labels = extract_all_features(
            model, tokenizer, train_samples, train_labels, args.max_length, args.device,
            profiler=profiler, phase_name="extraction_train",
        )

        # Extract features for test set
        logger.info("Extracting features for test set...")
        test_attn_diags, test_lap_diags, valid_test_labels = extract_all_features(
            model, tokenizer, test_samples, test_labels, args.max_length, args.device,
            profiler=profiler, phase_name="extraction_test",
        )

        # Free model
        del model
        torch.cuda.empty_cache()

        # Combine
        all_attn_diags = train_attn_diags + test_attn_diags
        all_lap_diags = train_lap_diags + test_lap_diags
        all_labels = torch.tensor(valid_train_labels + valid_test_labels, dtype=torch.long)
        split = {
            "train_idx": torch.arange(len(train_attn_diags)),
            "test_idx": torch.arange(len(train_attn_diags), len(all_attn_diags)),
        }

        # Cache to disk
        logger.info(f"Saving cache to {cache_file}")
        torch.save({
            "attn_diags": all_attn_diags,
            "lap_diags": all_lap_diags,
            "labels": all_labels,
            "split": split,
        }, cache_file)

    logger.info(
        f"Total valid samples: {len(all_attn_diags)} "
        f"(train={split['train_idx'].shape[0]}, test={split['test_idx'].shape[0]})"
    )
    logger.info(
        f"Label distribution: truthful={int((all_labels == 0).sum())}, "
        f"hallucinated={int((all_labels == 1).sum())}"
    )

    # 3. Train probes and evaluate
    logger.info("Training probes...")
    # CHANGED: time probe training phase
    probe_t0 = time.time()
    results = train_and_evaluate(
        all_attn_diags, all_lap_diags, all_labels, split,
        args.top_k_eigvals, args.pca_dim, args.random_seed,
    )
    profiler.record_phase_time("probe_training", time.time() - probe_t0)

    # CHANGED: record best probe's trainable params
    best_name = max(results, key=lambda k: results[k]["metrics"]["test_auc"])
    best_params = results[best_name]["metadata"]["trainable_params"]
    profiler.set_best_probe(best_params, best_name)

    # 4. Print and save results
    print_auroc_table(results, stats)

    # Save full results
    results_file = os.path.join(args.output_dir, "results.pt")
    torch.save(results, results_file)
    logger.info(f"Full results saved to {results_file}")

    # Save AUROC summary as JSON
    auroc_summary = {
        name: {
            "train_auc": r["metrics"]["train_auc"],
            "test_auc": r["metrics"]["test_auc"],
            "test_ap": r["metrics"]["test_average_precision"],
            "trainable_params": r["metadata"]["trainable_params"],
        }
        for name, r in results.items()
    }
    summary_file = os.path.join(args.output_dir, "auroc_summary.json")
    with open(summary_file, "w") as f:
        json.dump({"stats": stats, "results": auroc_summary}, f, indent=2)
    logger.info(f"AUROC summary saved to {summary_file}")

    # CHANGED: save profiling data
    profiler.save(args.output_dir)


if __name__ == "__main__":
    main()