"""Timing and memory helpers for the cost table (Table 1.5)."""

import os
import platform
import time

import psutil


def timed_call(fn, *args, **kwargs):
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start


def current_rss_mb():
    """Resident memory of this process now (not the peak)."""
    return psutil.Process().memory_info().rss / 1024 ** 2


def hardware_info():
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
    }