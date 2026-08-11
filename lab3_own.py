"""
Lab Session 03 - own hand-written implementation (no AI-generated code).
Importable module containing only the modular functions (no dataset-loading
or execution code) so it can be reused for unit testing (Lab 04, A2) and
performance comparison (Lab 04, A3).
"""

import numpy as np
import pandas as pd


# ==========================================
# A2. Functions for Encoding
# ==========================================

def label_encode(series):
    """Performs Label Encoding on a pandas Series."""
    unique_vals = list(series.unique())
    val_map = {val: idx for idx, val in enumerate(unique_vals)}
    encoded_series = series.map(val_map)
    return encoded_series, val_map


def one_hot_encode(df, column_name):
    """Performs One-Hot Encoding on a specific DataFrame column."""
    unique_vals = df[column_name].unique()
    encoded_df = df.copy()
    for val in unique_vals:
        encoded_df[f"{column_name}_{val}"] = (df[column_name] == val).astype(int)
    encoded_df = encoded_df.drop(columns=[column_name])
    return encoded_df


# ==========================================
# A4. Generalized Minkowski Distance Function
# ==========================================

def custom_minkowski(vec1, vec2, p):
    """Calculates Minkowski distance of order p between two vectors."""
    vec1, vec2 = np.array(vec1), np.array(vec2)
    distance = np.sum(np.abs(vec1 - vec2) ** p) ** (1 / p)
    return distance


# ==========================================
# A7. Vector Operations: Dot Product and Euclidean Norm
# ==========================================

def custom_dot_product(vec1, vec2):
    """Calculates the dot product of two N-dimensional vectors."""
    vec1, vec2 = np.array(vec1), np.array(vec2)
    return np.sum(vec1 * vec2)


def custom_vector_length(vec):
    """Calculates the Euclidean length (L2 norm) of a vector."""
    vec = np.array(vec)
    return np.sqrt(np.sum(vec ** 2))


# ==========================================
# A8. Descriptive Statistics Functions
# ==========================================

def custom_mean_var_std(data_array):
    """Calculates mean, variance, and standard deviation for a 1D array."""
    data_array = np.array(data_array)
    n = len(data_array)
    mean_val = np.sum(data_array) / n
    variance_val = np.sum((data_array - mean_val) ** 2) / n
    std_dev_val = np.sqrt(variance_val)
    return mean_val, variance_val, std_dev_val


def custom_matrix_stats(matrix):
    """Calculates column-wise mean and standard deviation for a 2D matrix."""
    matrix = np.array(matrix)
    num_cols = matrix.shape[1]
    means = []
    std_devs = []
    for c in range(num_cols):
        col_data = matrix[:, c]
        m, _, s = custom_mean_var_std(col_data)
        means.append(m)
        std_devs.append(s)
    return np.array(means), np.array(std_devs)


# ==========================================
# A11. Custom K-Means Implementation (loop-based, own version)
# ==========================================

def custom_kmeans(data_matrix, k, max_iters=100, random_state=42):
    """Implements basic K-Means clustering algorithm using custom distance logic."""
    data_matrix = np.array(data_matrix)
    n_samples, n_features = data_matrix.shape

    np.random.seed(random_state)
    random_indices = np.random.choice(n_samples, k, replace=False)
    centroids = data_matrix[random_indices]

    labels = np.zeros(n_samples)

    for _ in range(max_iters):
        new_labels = []
        for i in range(n_samples):
            distances = [custom_minkowski(data_matrix[i], centroid, p=2) for centroid in centroids]
            new_labels.append(np.argmin(distances))

        new_labels = np.array(new_labels)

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
