"""
Lab Session 04 - A1: Repeat Lab 03 experiments using an AI tool (Claude / Anthropic).

This file was generated with the assistance of Claude (Anthropic) as required by A1.
The function signatures and overall modular structure mirror Lab 03's own hand-written
version (label_encode, one_hot_encode, custom_minkowski, custom_dot_product,
custom_vector_length, custom_mean_var_std, custom_matrix_stats, custom_kmeans) so the
two versions can be fairly compared in A3.

Key difference from the Lab 03 version (intentional, and the basis for the A3
performance comparison): the AI-generated version below vectorizes distance
computation and cluster assignment across *all* points and centroids at once using
NumPy broadcasting, instead of using Python-level for-loops over samples/centroids.
This is a standard AI-suggested optimization for K-Means and is expected to be
noticeably faster on larger datasets, at the cost of higher peak memory use.

# Generated using Claude (Anthropic) - Lab Session 04, A1
"""

import numpy as np
import pandas as pd


# ==========================================
# A2 (from Lab 03). Encoding functions - AI-generated version
# ==========================================

def label_encode(series):
    """Performs Label Encoding on a pandas Series (vectorized via pandas.factorize)."""
    codes, uniques = pd.factorize(series)
    val_map = {val: idx for idx, val in enumerate(uniques)}
    encoded_series = pd.Series(codes, index=series.index)
    return encoded_series, val_map


def one_hot_encode(df, column_name):
    """Performs One-Hot Encoding on a specific DataFrame column (vectorized via pandas.get_dummies)."""
    dummies = pd.get_dummies(df[column_name], prefix=column_name).astype(int)
    encoded_df = pd.concat([df.drop(columns=[column_name]), dummies], axis=1)
    return encoded_df


# ==========================================
# A4 (from Lab 03). Generalized Minkowski Distance - AI-generated version
# ==========================================

def custom_minkowski(vec1, vec2, p):
    """Calculates Minkowski distance of order p between two vectors (same formula as Lab 03)."""
    vec1, vec2 = np.asarray(vec1, dtype=float), np.asarray(vec2, dtype=float)
    return np.sum(np.abs(vec1 - vec2) ** p) ** (1.0 / p)


def minkowski_distance_matrix(points, centroids, p=2):
    """
    AI-suggested vectorized extension: computes the Minkowski distance from every
    point to every centroid in a single broadcasted NumPy expression, instead of a
    nested Python loop. Returns an (n_points, k_centroids) distance matrix.
    """
    points = np.asarray(points, dtype=float)
    centroids = np.asarray(centroids, dtype=float)
    # points[:, None, :]  -> (n_points, 1, n_features)
    # centroids[None,:,:] -> (1, k_centroids, n_features)
    diff = np.abs(points[:, None, :] - centroids[None, :, :]) ** p
    return diff.sum(axis=2) ** (1.0 / p)


# ==========================================
# A7 (from Lab 03). Dot Product and Euclidean Norm - AI-generated version
# ==========================================

def custom_dot_product(vec1, vec2):
    """Calculates the dot product of two N-dimensional vectors."""
    vec1, vec2 = np.asarray(vec1, dtype=float), np.asarray(vec2, dtype=float)
    return float(np.sum(vec1 * vec2))


def custom_vector_length(vec):
    """Calculates the Euclidean length (L2 norm) of a vector."""
    vec = np.asarray(vec, dtype=float)
    return float(np.sqrt(np.sum(vec ** 2)))


# ==========================================
# A8 (from Lab 03). Descriptive Statistics - AI-generated version
# ==========================================

def custom_mean_var_std(data_array):
    """Calculates mean, variance, and standard deviation for a 1D array."""
    data_array = np.asarray(data_array, dtype=float)
    n = data_array.shape[0]
    mean_val = data_array.sum() / n
    variance_val = ((data_array - mean_val) ** 2).sum() / n
    std_dev_val = np.sqrt(variance_val)
    return mean_val, variance_val, std_dev_val


def custom_matrix_stats(matrix):
    """
    AI-suggested vectorized version: computes column-wise mean and std for a 2D
    matrix in one shot using axis-wise NumPy reductions, instead of looping over
    columns and calling custom_mean_var_std() once per column.
    """
    matrix = np.asarray(matrix, dtype=float)
    means = matrix.mean(axis=0)
    std_devs = matrix.std(axis=0)
    return means, std_devs


# ==========================================
# A11 (from Lab 03). Custom K-Means - AI-generated, vectorized version
# ==========================================

def custom_kmeans(data_matrix, k, max_iters=100, random_state=42):
    """
    Vectorized K-Means implementation (AI-generated).

    Functionally equivalent to the Lab 03 hand-written version (same algorithm:
    random centroid init -> assign -> recompute -> repeat until convergence),
    but the assignment step uses minkowski_distance_matrix() to compute all
    point-to-centroid distances in one vectorized NumPy call instead of a
    Python-level nested loop over samples and centroids.
    """
    data_matrix = np.asarray(data_matrix, dtype=float)
    n_samples, n_features = data_matrix.shape

    rng = np.random.default_rng(random_state)
    random_indices = rng.choice(n_samples, size=k, replace=False)
    centroids = data_matrix[random_indices].copy()

    labels = np.zeros(n_samples, dtype=int)

    for _ in range(max_iters):
        # Vectorized assignment step (this is the main AI-suggested optimization)
        distances = minkowski_distance_matrix(data_matrix, centroids, p=2)
        new_labels = np.argmin(distances, axis=1)

        # Vectorized centroid update
        new_centroids = np.zeros((k, n_features))
        for c in range(k):
            cluster_points = data_matrix[new_labels == c]
            if len(cluster_points) > 0:
                new_centroids[c], _ = custom_matrix_stats(cluster_points)
            else:
                new_centroids[c] = centroids[c]

        if np.allclose(centroids, new_centroids):
            labels = new_labels
            break

        centroids = new_centroids
        labels = new_labels

    return centroids, labels
