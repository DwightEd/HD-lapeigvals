"""Profiling utilities for LapEigvals RAGTruth experiments.

Tracks the 6 metrics needed for rebuttal comparison table:
  1. Trainable Params       — from best logistic regression probe
  2. Training Time          — wall-clock total (extraction + probe)
  3. Per-sample Inference   — avg test sample time (extraction + probe predict)
  4. Total FLOPs            — estimated from LLM fwd pass formula
  5. GPU Peak Memory        — max across all extraction samples
  6. GPU Utilization        — sampled via nvidia-smi during extraction

Place this file in scripts/ragtruth/ alongside run_ragtruth_experiment.py.
"""

import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _gpu_utilization(device_idx: int = 0) -> float | None:
    """Query current GPU utilization % via nvidia-smi."""
    try:
        r = subprocess.run(
            ["nvidia-smi", f"--id={device_idx}",
             "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0:
            return float(r.stdout.strip())
    except Exception:
        pass
    return None


@dataclass
class PhaseMetrics:
    name: str = ""
    total_time_seconds: float = 0.0
    num_samples: int = 0
    num_skipped: int = 0
    sample_times: list[float] = field(default_factory=list)
    seq_lens: list[int] = field(default_factory=list)
    gpu_peaks_mb: list[float] = field(default_factory=list)
    gpu_utils: list[float] = field(default_factory=list)


class LapEigvalsProfiler:
    """Tracks per-phase and per-sample profiling data for LapEigvals."""

    def __init__(self, device: str = "cuda:0"):
        self.device = device
        self.device_idx = int(device.split(":")[-1]) if ":" in device else 0
        self.phases: dict[str, PhaseMetrics] = {}
        self.global_start = time.time()

        # Set after model loads
        self.model_num_layers = 0
        self.model_hidden_size = 0
        self.model_intermediate_size = 0

        # Set after probe training
        self.trainable_params = 0
        self.best_probe_name = ""

        # Internal state
        self._cur_phase: str | None = None
        self._phase_t0 = 0.0
        self._sample_t0 = 0.0
        self._buf_times: list[float] = []
        self._buf_seqlens: list[int] = []
        self._buf_peaks: list[float] = []
        self._buf_utils: list[float] = []
        self._buf_skip = 0
        self._cur_seqlen = 0

    # ---- Config setters ----

    def set_model_config(self, model) -> None:
        """Extract L, d, d_ff from a loaded HuggingFace model."""
        cfg = model.config
        self.model_num_layers = cfg.num_hidden_layers
        self.model_hidden_size = cfg.hidden_size
        # SwiGLU/GatedMLP
        self.model_intermediate_size = getattr(cfg, "intermediate_size", 0)
        logger.info(f"[Profiler] L={self.model_num_layers}, d={self.model_hidden_size}, "
                    f"d_ff={self.model_intermediate_size}")

    def set_best_probe(self, params: int, name: str) -> None:
        self.trainable_params = params
        self.best_probe_name = name

    # ---- Phase / sample tracking ----

    def begin_phase(self, name: str) -> None:
        self._cur_phase = name
        self._phase_t0 = time.time()
        self._buf_times, self._buf_seqlens = [], []
        self._buf_peaks, self._buf_utils = [], []
        self._buf_skip = 0

    def begin_sample(self, seq_len: int = 0) -> None:
        self._cur_seqlen = seq_len
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        self._sample_t0 = time.time()

    def end_sample(self, seq_len: int | None = None) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self._buf_times.append(time.time() - self._sample_t0)
        self._buf_seqlens.append(seq_len if seq_len is not None else self._cur_seqlen)
        if torch.cuda.is_available():
            self._buf_peaks.append(
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 2))
        # sample GPU util every 5 samples
        if len(self._buf_times) % 5 == 0:
            u = _gpu_utilization(self.device_idx)
            if u is not None:
                self._buf_utils.append(u)

    def record_skip(self) -> None:
        self._buf_skip += 1

    def end_phase(self) -> None:
        pm = PhaseMetrics(
            name=self._cur_phase or "unknown",
            total_time_seconds=time.time() - self._phase_t0,
            num_samples=len(self._buf_times),
            num_skipped=self._buf_skip,
            sample_times=list(self._buf_times),
            seq_lens=list(self._buf_seqlens),
            gpu_peaks_mb=list(self._buf_peaks),
            gpu_utils=list(self._buf_utils),
        )
        self.phases[pm.name] = pm
        self._cur_phase = None
        avg_t = np.mean(self._buf_times) if self._buf_times else 0
        peak = max(self._buf_peaks) / 1024 if self._buf_peaks else 0
        util = np.mean(self._buf_utils) if self._buf_utils else 0
        logger.info(f"[Profiler] '{pm.name}': {pm.num_samples} samples, "
                    f"{pm.total_time_seconds:.1f}s, {avg_t:.2f}s/sample, "
                    f"peak {peak:.1f}GB, util {util:.0f}%")

    def record_phase_time(self, name: str, seconds: float) -> None:
        """Record a phase that has no per-sample data (e.g. probe training)."""
        self.phases[name] = PhaseMetrics(name=name, total_time_seconds=seconds)

    # ---- Compute the 6 key metrics ----

    def _training_time(self) -> float:
        return sum(pm.total_time_seconds for pm in self.phases.values())

    def _per_sample_inference(self) -> float:
        """Avg time per test sample = extraction_test avg."""
        pm = self.phases.get("extraction_test")
        if pm and pm.sample_times:
            return float(np.mean(pm.sample_times))
        return 0.0

    def _gpu_peak_gb(self) -> float:
        peak = 0.0
        for n, pm in self.phases.items():
            if n.startswith("extraction") and pm.gpu_peaks_mb:
                peak = max(peak, max(pm.gpu_peaks_mb))
        return peak / 1024

    def _gpu_util_avg(self) -> float:
        all_u: list[float] = []
        for n, pm in self.phases.items():
            if n.startswith("extraction"):
                all_u.extend(pm.gpu_utils)
        return float(np.mean(all_u)) if all_u else 0.0

    def _estimate_flops(self) -> dict:
        L = self.model_num_layers
        d = self.model_hidden_size
        d_ff = self.model_intermediate_size
        if L == 0 or d == 0:
            return {"note": "model config not set"}

        all_seqlens: list[int] = []
        n_samples = 0
        for n, pm in self.phases.items():
            if n.startswith("extraction"):
                all_seqlens.extend(pm.seq_lens)
                n_samples += pm.num_samples
        if not all_seqlens:
            return {"note": "no extraction samples"}

        avg_N = float(np.mean(all_seqlens))
        per_layer = (2 * 4 * avg_N * d * d          # attn proj
                     + 2 * 2 * avg_N * avg_N * d     # attn score
                     + 2 * 3 * avg_N * d * d_ff)     # FFN
        fwd = L * per_layer * 1.2                     # eager overhead
        total = n_samples * fwd
        return {
            "total_flops": f"{total:.2e}",
            "per_sample_flops": f"{fwd:.2e}",
            "num_fwd_passes": n_samples,
            "avg_seq_len": round(avg_N, 1),
            "note": "estimated, eager overhead 1.2x, probe FLOPs negligible",
        }

    # ---- Output ----

    def save(self, output_dir: str) -> None:
        os.makedirs(output_dir, exist_ok=True)

        hw = {}
        if torch.cuda.is_available():
            hw["device_name"] = torch.cuda.get_device_name(self.device_idx)
            hw["gpu_memory_total_gb"] = round(
                torch.cuda.get_device_properties(self.device_idx).total_mem / (1024**3), 1)

        training_time = self._training_time()
        per_sample_inf = self._per_sample_inference()
        flops = self._estimate_flops()

        key_metrics = {
            "trainable_params": self.trainable_params,
            "best_probe": self.best_probe_name,
            "training_time_seconds": round(training_time, 1),
            "per_sample_inference_seconds": round(per_sample_inf, 4),
            "per_sample_inference_ms": round(per_sample_inf * 1000, 1),
            "total_flops": flops.get("total_flops", "N/A"),
            "flops_detail": flops,
            "gpu_peak_memory_gb": round(self._gpu_peak_gb(), 1),
            "gpu_utilization_pct": round(self._gpu_util_avg(), 0),
        }

        phases_out = {}
        for n, pm in self.phases.items():
            avg_t = float(np.mean(pm.sample_times)) if pm.sample_times else 0
            peak = max(pm.gpu_peaks_mb) / 1024 if pm.gpu_peaks_mb else 0
            util = float(np.mean(pm.gpu_utils)) if pm.gpu_utils else 0
            phases_out[n] = {
                "time_seconds": round(pm.total_time_seconds, 2),
                "num_samples": pm.num_samples,
                "num_skipped": pm.num_skipped,
                "avg_time_per_sample": round(avg_t, 4),
                "gpu_peak_gb": round(peak, 2),
                "gpu_utilization_avg": round(util, 1),
                "avg_seq_len": round(float(np.mean(pm.seq_lens)), 1) if pm.seq_lens else 0,
                "max_seq_len": max(pm.seq_lens) if pm.seq_lens else 0,
            }

        summary = {
            "method": "LapEigvals",
            "hardware": hw,
            "key_metrics": key_metrics,
            "phases": phases_out,
        }

        path = os.path.join(output_dir, "profiling_summary.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Profiling summary → {path}")

        # detailed per-sample
        det = {n: {"sample_times": [round(t, 4) for t in pm.sample_times],
                    "seq_lens": pm.seq_lens}
               for n, pm in self.phases.items()}
        det_path = os.path.join(output_dir, "profiling_detailed.json")
        with open(det_path, "w") as f:
            json.dump(det, f, indent=2)

        self._print(summary)

    def _print(self, s: dict) -> None:
        km = s["key_metrics"]
        hw = s.get("hardware", {})
        print("\n" + "=" * 70)
        print("  LapEigvals Profiling Report")
        print("=" * 70)
        if hw.get("device_name"):
            print(f"  GPU: {hw['device_name']} ({hw.get('gpu_memory_total_gb',0):.1f} GB)")
        print()
        print(f"  Trainable Params:      {km['trainable_params']:,}  ({km['best_probe']})")
        print(f"  Training Time:         {km['training_time_seconds']:.1f} s")
        print(f"  Per-sample Inference:  {km['per_sample_inference_ms']:.1f} ms")
        print(f"  Total FLOPs:           {km['total_flops']}")
        print(f"  GPU Peak Memory:       {km['gpu_peak_memory_gb']:.1f} GB")
        print(f"  GPU Utilization:       {km['gpu_utilization_pct']:.0f}%")
        print()
        fmt = f"  {'Phase':<22} {'Time':>8} {'N':>6} {'s/samp':>8} {'Peak':>8} {'Util':>6}"
        print(fmt)
        print("  " + "-" * 60)
        for n, ps in s["phases"].items():
            pk = f"{ps['gpu_peak_gb']:.1f}GB" if ps["gpu_peak_gb"] else "-"
            ut = f"{ps['gpu_utilization_avg']:.0f}%" if ps["gpu_utilization_avg"] else "-"
            ns = str(ps["num_samples"]) if ps["num_samples"] else "-"
            at = f"{ps['avg_time_per_sample']:.3f}" if ps["avg_time_per_sample"] else "-"
            print(f"  {n:<22} {ps['time_seconds']:>7.1f}s {ns:>6} {at:>8} {pk:>8} {ut:>6}")
        print("=" * 70 + "\n")