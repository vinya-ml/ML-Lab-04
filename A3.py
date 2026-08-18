# AI Tool Used: Claude (Anthropic)
# Lab 04 - A3: Performance Comparison

import numpy as np
import pandas as pd
import time
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Lab4_A4 import minkowski_distance as minkowski_ai
from Lab4_A7 import dot_product as dot_ai, euclidean_norm as norm_ai
from Lab4_A8 import calculate_mean as mean_ai, calculate_variance as var_ai, calculate_std as std_ai
from Lab4_A11 import kmeans as kmeans_ai


# ============================================================================
# Lab 03 Original Implementations
# ============================================================================

def minkowski_lab03(p1, p2, p):
    return sum(abs(a - b) ** p for a, b in zip(p1, p2)) ** (1 / p)

def dot_lab03(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def norm_lab03(v):
    return math.sqrt(sum(x ** 2 for x in v))

def mean_lab03(values):
    return sum(values) / len(values)

def var_lab03(values):
    m = mean_lab03(values)
    return sum((x - m) ** 2 for x in values) / len(values)

def std_lab03(values):
    return math.sqrt(var_lab03(values))

def euc_lab03(p1, p2):
    return np.sqrt(np.sum((p1 - p2) ** 2))

def kmeans_lab03(data, k=3, max_iter=100):
    centroids = data[:k].copy()
    for _ in range(max_iter):
        clusters = []
        for point in data:
            distances = [euc_lab03(point, c) for c in centroids]
            clusters.append(np.argmin(distances))
        clusters = np.array(clusters)
        new_cents = []
        for i in range(k):
            cp = data[clusters == i]
            new_cents.append(np.mean(cp, axis=0) if len(cp) > 0 else centroids[i])
        new_cents = np.array(new_cents)
        if np.allclose(centroids, new_cents):
            break
        centroids = new_cents
    return clusters, centroids


# ============================================================================
# Utilities
# ============================================================================

def measure_time(func, *args, **kwargs):
    start = time.perf_counter()
    result = func(*args, **kwargs)
    end = time.perf_counter()
    return end - start, result

def gen_data(n, features=2, clusters=3):
    np.random.seed(42)
    data = []
    pts = n // clusters
    for _ in range(clusters):
        center = np.random.uniform(0, 100, features)
        data.append(center + np.random.randn(pts, features) * 5)
    return np.vstack(data)


# ============================================================================
# Tests
# ============================================================================

def test_functional_correctness():
    print("=" * 70)
    print("FUNCTIONAL CORRECTNESS")
    print("=" * 70)

    v1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    v2 = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    values = [10.0, 20.0, 30.0, 40.0, 50.0]

    print(f"\n{'Function':<25} {'Lab 03':<20} {'AI Version':<20} {'Match':<10}")
    print("-" * 75)

    tests = [
        ("Minkowski (p=1)", minkowski_lab03(v1, v2, 1), minkowski_ai(v1, v2, 1)),
        ("Minkowski (p=2)", minkowski_lab03(v1, v2, 2), minkowski_ai(v1, v2, 2)),
        ("Dot Product", dot_lab03(v1, v2), dot_ai(v1, v2)),
        ("Euclidean Norm", norm_lab03(v1), norm_ai(v1)),
        ("Mean", mean_lab03(values), mean_ai(values)),
        ("Variance", var_lab03(values), var_ai(values)),
        ("Std Dev", std_lab03(values), std_ai(values)),
    ]

    for name, l3, ai in tests:
        match = "PASS" if abs(l3 - ai) < 1e-10 else "FAIL"
        print(f"{name:<25} {l3:<20.6f} {ai:<20.6f} {match:<10}")


def test_minkowski_perf():
    print("\n" + "=" * 70)
    print("A4/A5: Minkowski Distance Performance")
    print("=" * 70)

    sizes = [100, 500, 1000, 5000]
    n_trials = 100

    print(f"\n{'Size':<10} {'Lab 03 (ms)':<15} {'AI (ms)':<15} {'Speedup':<10}")
    print("-" * 50)

    for size in sizes:
        v1 = np.random.rand(size)
        v2 = np.random.rand(size)

        t_l3, _ = measure_time(lambda: [minkowski_lab03(v1, v2, 2) for _ in range(n_trials)])
        t_ai, _ = measure_time(lambda: [minkowski_ai(v1, v2, 2) for _ in range(n_trials)])

        l3_ms = t_l3 * 1000 / n_trials
        ai_ms = t_ai * 1000 / n_trials
        print(f"{size:<10} {l3_ms:<15.4f} {ai_ms:<15.4f} {l3_ms/ai_ms if ai_ms > 0 else 0:<10.2f}x")


def test_dot_norm_perf():
    print("\n" + "=" * 70)
    print("A7: Dot Product & Norm Performance")
    print("=" * 70)

    sizes = [100, 500, 1000, 5000]
    n_trials = 100

    print(f"\n{'Size':<10} {'Func':<12} {'Lab 03 (ms)':<15} {'AI (ms)':<15} {'Speedup':<10}")
    print("-" * 62)

    for size in sizes:
        v1 = np.random.rand(size)
        v2 = np.random.rand(size)

        t, _ = measure_time(lambda: [dot_lab03(v1, v2) for _ in range(n_trials)])
        t2, _ = measure_time(lambda: [dot_ai(v1, v2) for _ in range(n_trials)])
        print(f"{size:<10} {'Dot':<12} {t*1000/n_trials:<15.4f} {t2*1000/n_trials:<15.4f} {t/t2 if t2 > 0 else 0:<10.2f}x")

        t, _ = measure_time(lambda: [norm_lab03(v1) for _ in range(n_trials)])
        t2, _ = measure_time(lambda: [norm_ai(v1) for _ in range(n_trials)])
        print(f"{'':<10} {'Norm':<12} {t*1000/n_trials:<15.4f} {t2*1000/n_trials:<15.4f} {t/t2 if t2 > 0 else 0:<10.2f}x")


def test_stats_perf():
    print("\n" + "=" * 70)
    print("A8/A9: Statistical Functions Performance")
    print("=" * 70)

    sizes = [100, 500, 1000, 5000]
    n_trials = 100

    print(f"\n{'Size':<10} {'Func':<12} {'Lab 03 (ms)':<15} {'AI (ms)':<15} {'Speedup':<10}")
    print("-" * 62)

    for size in sizes:
        values = np.random.rand(size).tolist()

        t, _ = measure_time(lambda: [mean_lab03(values) for _ in range(n_trials)])
        t2, _ = measure_time(lambda: [mean_ai(values) for _ in range(n_trials)])
        print(f"{size:<10} {'Mean':<12} {t*1000/n_trials:<15.4f} {t2*1000/n_trials:<15.4f} {t/t2 if t2 > 0 else 0:<10.2f}x")

        t, _ = measure_time(lambda: [var_lab03(values) for _ in range(n_trials)])
        t2, _ = measure_time(lambda: [var_ai(values) for _ in range(n_trials)])
        print(f"{'':<10} {'Variance':<12} {t*1000/n_trials:<15.4f} {t2*1000/n_trials:<15.4f} {t/t2 if t2 > 0 else 0:<10.2f}x")

        t, _ = measure_time(lambda: [std_lab03(values) for _ in range(n_trials)])
        t2, _ = measure_time(lambda: [std_ai(values) for _ in range(n_trials)])
        print(f"{'':<10} {'Std Dev':<12} {t*1000/n_trials:<15.4f} {t2*1000/n_trials:<15.4f} {t/t2 if t2 > 0 else 0:<10.2f}x")


def test_kmeans_perf():
    print("\n" + "=" * 70)
    print("A11: K-Means Performance")
    print("=" * 70)

    sample_sizes = [100, 500, 1000]
    k = 3

    print(f"\n{'Samples':<12} {'Lab 03 (s)':<15} {'AI (s)':<15} {'Speedup':<10}")
    print("-" * 52)

    for n in sample_sizes:
        data = gen_data(n, k=k)

        t_l3, _ = measure_time(kmeans_lab03, data, k)
        t_ai, _ = measure_time(kmeans_ai, data, k)

        print(f"{n:<12} {t_l3:<15.4f} {t_ai:<15.4f} {t_l3/t_ai if t_ai > 0 else 0:<10.2f}x")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    test_functional_correctness()
    test_minkowski_perf()
    test_dot_norm_perf()
    test_stats_perf()
    test_kmeans_perf()

    print("\n" + "=" * 70)
    print("ALL TESTS COMPLETE")
    print("=" * 70)
