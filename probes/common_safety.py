"""Shared safety infra for STEER_SCALE_DUAL_PILOT_HANDOFF.md §2.

Used by every training/eval script in probes/pilotA_steering/ and
probes/pilotB_scale/. Not a general-purpose library beyond this project's
needs -- kept intentionally small.
"""
import os
import time
import json
import threading
import subprocess

import psutil
import torch

TOTAL_RAM_BYTES = psutil.virtual_memory().total
TOTAL_VRAM_BYTES = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0

RSS_ABORT_FRAC = 0.75   # §2.3 hard-abort threshold
RSS_LAUNCH_FRAC = 0.60  # §2.2 dry-run projection gate
VRAM_LAUNCH_FRAC = 0.80  # §2.2 dry-run projection gate


def check_gpu_idle(context=''):
    """§2.4 GPU etiquette: print foreign processes, never auto-confirm silently."""
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                           '--format=csv,noheader'], capture_output=True, text=True)
    procs = [l for l in out.stdout.strip().splitlines() if l.strip()]
    print(f"[nvidia-smi{' ' + context if context else ''}] compute processes: "
          f"{procs if procs else 'none (idle)'}", flush=True)
    return procs


def rss_bytes():
    return psutil.Process(os.getpid()).memory_info().rss


class Watchdog:
    """§2.3 runtime watchdog: polls RSS every 30s, logs RSS+VRAM, hard-aborts
    the process if RSS exceeds RSS_ABORT_FRAC of total system RAM.
    """
    def __init__(self, log_path, poll_sec=30, abort_frac=RSS_ABORT_FRAC):
        self.log_path = log_path
        self.poll_sec = poll_sec
        self.abort_frac = abort_frac
        self._stop = threading.Event()
        self._thread = None
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def _run(self):
        with open(self.log_path, 'a') as f:
            while not self._stop.is_set():
                rss = rss_bytes()
                vram = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
                frac = rss / TOTAL_RAM_BYTES
                f.write(json.dumps({
                    't': time.time(), 'rss_mb': rss / 2**20, 'rss_frac': frac,
                    'vram_mb': vram / 2**20,
                }) + '\n')
                f.flush()
                if frac > self.abort_frac:
                    f.write(json.dumps({'t': time.time(),
                                         'ABORT': f'RSS {frac:.1%} > {self.abort_frac:.0%} of system RAM'}) + '\n')
                    f.flush()
                    print(f"[watchdog] HARD ABORT: RSS {frac:.1%} exceeds {self.abort_frac:.0%} "
                          f"of system RAM ({rss/2**30:.1f} GiB)", flush=True)
                    os._exit(137)
                self._stop.wait(self.poll_sec)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def project_dry_run_exact(measured_peak_rss_bytes, measured_peak_vram_bytes,
                           dry_variable_bytes, full_variable_bytes, safety_margin=1.15):
    """Exact-formula projection, for when the dry-run/full-run "variable" delta
    is small/noisy relative to fixed overhead (see PREFLIGHT.md's Pilot B note:
    a naive linear rescale of a small noisy delta by 1/subsample_frac produces
    wild overestimates when most of that delta is actually fixed startup cost,
    not genuinely proportional to row count).

    Caller must know, from the dataset's own fixed dtype/shape formulas (not
    extrapolation), the exact byte count of the row-count-proportional tensors
    at dry-run scale (`dry_variable_bytes`) and at full scale
    (`full_variable_bytes`) -- e.g. n_rows * max_len * 8 bytes for an int64 seq
    tensor. Everything else measured in the dry run (CUDA context, DataLoader
    worker overhead, python/import overhead) is treated as fixed and taken
    directly from `measured_peak_rss_bytes` unchanged.
    """
    projected_rss = (measured_peak_rss_bytes - dry_variable_bytes + full_variable_bytes) * safety_margin
    projected_vram = measured_peak_vram_bytes  # VRAM independent of dataset row count (see project_dry_run)
    return {
        'projected_rss_bytes': projected_rss,
        'projected_rss_frac_of_ram': projected_rss / TOTAL_RAM_BYTES,
        'projected_vram_bytes': projected_vram,
        'projected_vram_frac_of_gpu': (projected_vram / TOTAL_VRAM_BYTES) if TOTAL_VRAM_BYTES else None,
        'launch_ok': (projected_rss / TOTAL_RAM_BYTES <= RSS_LAUNCH_FRAC)
                     and (TOTAL_VRAM_BYTES == 0 or projected_vram / TOTAL_VRAM_BYTES <= VRAM_LAUNCH_FRAC),
        'method': 'exact_formula_with_safety_margin', 'safety_margin': safety_margin,
    }


def project_dry_run(peak_rss_bytes, peak_vram_bytes, subsample_frac, fixed_overhead_bytes=0):
    """Linear extrapolation of a dry-run's peak RSS/VRAM to full scale.

    fixed_overhead_bytes: portion of peak_rss_bytes that does NOT scale with
    data volume (model params, CUDA context, python/import overhead) --
    conservatively pass 0 (i.e. assume fully linear, the more pessimistic
    projection) unless a script has a principled fixed/variable split.
    """
    variable_rss = max(peak_rss_bytes - fixed_overhead_bytes, 0)
    projected_rss = fixed_overhead_bytes + variable_rss / subsample_frac
    # VRAM for this project's scripts is dominated by (embedding tables + per-batch
    # logits), both independent of *dataset size* (only of batch size/catalog size,
    # which dry-run and full-run share) -- so VRAM is NOT rescaled by subsample_frac.
    projected_vram = peak_vram_bytes
    return {
        'projected_rss_bytes': projected_rss,
        'projected_rss_frac_of_ram': projected_rss / TOTAL_RAM_BYTES,
        'projected_vram_bytes': projected_vram,
        'projected_vram_frac_of_gpu': (projected_vram / TOTAL_VRAM_BYTES) if TOTAL_VRAM_BYTES else None,
        'launch_ok': (projected_rss / TOTAL_RAM_BYTES <= RSS_LAUNCH_FRAC)
                     and (TOTAL_VRAM_BYTES == 0 or projected_vram / TOTAL_VRAM_BYTES <= VRAM_LAUNCH_FRAC),
    }
