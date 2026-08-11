"""
Lab Session 04 - A3: Performance comparison of 2 versions of K-Means
(own hand-written, loop-based vs. AI-generated, vectorized).

Run with: python compare_kmeans_performance.py

# Generated using Claude (Anthropic) - Lab Session 04, A3
"""

import time
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

import lab3_own as own
import lab4_ai_generated as ai


def time_kmeans(kmeans_fn, data, k, repeats=5, **kwargs):
    times = []
    last_labels = None
    for _ in range(repeats):
        start = time.perf_counter()
        _, labels = kmeans_fn(data, k=k, **kwargs)
        end = time.perf_counter()
        times.append(end - start)
        last_labels = labels
    return np.mean(times), np.std(times), last_labels


def run_comparison(n_samples, n_features, k, repeats=5):
    print(f"\n--- n_samples={n_samples}, n_features={n_features}, k={k} ---")
    X, true_labels = make_blobs(
        n_samples=n_samples, n_features=n_features, centers=k,
        cluster_std=1.5, random_state=42
    )

    own_mean, own_std, own_labels = time_kmeans(
        own.custom_kmeans, X, k, repeats=repeats, max_iters=50, random_state=0
    )
    ai_mean, ai_std, ai_labels = time_kmeans(
        ai.custom_kmeans, X, k, repeats=repeats, max_iters=50, random_state=0
    )

    speedup = own_mean / ai_mean if ai_mean > 0 else float("inf")

    own_ari = adjusted_rand_score(true_labels, own_labels)
    ai_ari = adjusted_rand_score(true_labels, ai_labels)
    agreement_ari = adjusted_rand_score(own_labels, ai_labels)

    print(f"Own (loop-based)      : {own_mean:.4f}s (+/- {own_std:.4f}s) | "
          f"ARI vs true labels: {own_ari:.4f}")
    print(f"AI-generated (vector) : {ai_mean:.4f}s (+/- {ai_std:.4f}s) | "
          f"ARI vs true labels: {ai_ari:.4f}")
    print(f"Speedup (own / AI)    : {speedup:.2f}x")
    print(f"Agreement between own and AI cluster assignments (ARI): {agreement_ari:.4f}")

    return {
        "n_samples": n_samples, "n_features": n_features, "k": k,
        "own_mean_time": own_mean, "ai_mean_time": ai_mean, "speedup": speedup,
        "own_ari": own_ari, "ai_ari": ai_ari, "agreement_ari": agreement_ari,
    }


if __name__ == "__main__":
    print("=== A3: Performance Comparison - Own vs AI-Generated K-Means ===")

    configs = [
        dict(n_samples=100, n_features=2, k=3),
        dict(n_samples=500, n_features=4, k=3),
        dict(n_samples=2000, n_features=8, k=4),
        dict(n_samples=5000, n_features=10, k=5),
    ]

    results = [run_comparison(**cfg) for cfg in configs]

    print("\n=== Summary Table ===")
    print(f"{'n_samples':>10} {'n_features':>10} {'k':>3} "
          f"{'own(s)':>10} {'ai(s)':>10} {'speedup':>8} {'agreement(ARI)':>15}")
    for r in results:
        print(f"{r['n_samples']:>10} {r['n_features']:>10} {r['k']:>3} "
              f"{r['own_mean_time']:>10.4f} {r['ai_mean_time']:>10.4f} "
              f"{r['speedup']:>7.2f}x {r['agreement_ari']:>15.4f}")
