"""CONTROL-T4 Stage A shared timing utilities. Dataset-agnostic: percentile stats, a
CUDA-synchronized single-request timer, resource sampling (RSS/VRAM), and JSON plumbing.
"""
import os
import time
import json

import numpy as np
import psutil
import torch


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f'{o.__class__.__name__} not JSON serializable')


def rss_gib():
    return psutil.Process(os.getpid()).memory_info().rss / 2**30


def time_reps(fn, n_reps=200, n_warmup=20, device='cuda'):
    """Times `fn()` (a zero-arg callable performing ONE request's full timed region, ending
    with the top-K item ids materialized on CPU so no lazy CUDA op is deferred past the timer)
    n_warmup + n_reps times, discarding the warmup. Returns per-rep latencies in milliseconds
    plus peak VRAM/RSS observed across the timed reps.

    CUDA synchronization: torch.cuda.synchronize() brackets each timed call so the GPU queue is
    fully drained before starting and before stopping the clock -- necessary because CUDA kernel
    launches are asynchronous and an un-synchronized wall-clock read would time only the (cheap)
    launch, not the (real) compute.
    """
    if device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for _ in range(n_warmup):
        fn()
    if device == 'cuda':
        torch.cuda.synchronize()
    lat_ms = np.empty(n_reps, dtype=np.float64)
    peak_rss = rss_gib()
    for i in range(n_reps):
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if device == 'cuda':
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        lat_ms[i] = (t1 - t0) * 1000.0
        peak_rss = max(peak_rss, rss_gib())
    peak_vram_mib = (torch.cuda.max_memory_allocated() / 2**20) if device == 'cuda' else 0.0
    return lat_ms, peak_rss, peak_vram_mib


def summarize_latencies(lat_ms, n_bootstrap=10000, seed=1997):
    median = float(np.median(lat_ms))
    p95 = float(np.percentile(lat_ms, 95))
    p99 = float(np.percentile(lat_ms, 99))
    rps = 1000.0 / median if median > 0 else float('inf')
    rng = np.random.default_rng(seed)
    n = len(lat_ms)
    boot_medians = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        boot_medians[i] = np.median(lat_ms[idx])
    lo, hi = np.percentile(boot_medians, [2.5, 97.5])
    anomaly = (p99 / median) > 10 if median > 0 else False
    return {'median_ms': median, 'p95_ms': p95, 'p99_ms': p99, 'ci95_median_ms': [float(lo), float(hi)],
            'rps': rps, 'n_timed': n, 'p99_over_median': (p99 / median) if median > 0 else None,
            'anomaly_p99_gt_10x_median': bool(anomaly)}


def tie_band_ratio(a_median_ms, b_median_ms):
    """A1's multiplicative analogue (§5): ratio inside [1/1.2, 1.2] -> TIE regardless of CI."""
    if a_median_ms <= 0 or b_median_ms <= 0:
        return None, 'undefined'
    ratio = a_median_ms / b_median_ms
    if (1 / 1.2) <= ratio <= 1.2:
        return ratio, 'TIE'
    return ratio, ('A_SLOWER' if ratio > 1.2 else 'A_FASTER')
