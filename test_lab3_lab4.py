"""
Lab Session 04 - A2: Unit tests for Lab 03 and Lab 04 modular functions.

Run with: pytest test_lab3_lab4.py -v

# Generated using Claude (Anthropic) - Lab Session 04, A2
"""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import minkowski as scipy_minkowski

import lab3_own as own
import lab4_ai_generated as ai


# ---------- Shared test fixtures ----------

@pytest.fixture
def sample_vectors():
    rng = np.random.default_rng(0)
    return rng.random(10), rng.random(10)


@pytest.fixture
def sample_matrix():
    rng = np.random.default_rng(1)
    return rng.random((50, 4))


@pytest.fixture
def sample_series():
    return pd.Series(["A", "B", "A", "C", "B", "A"])


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "id": range(6),
        "status": ["single", "married", "single", "divorced", "married", "single"],
    })


@pytest.fixture
def separable_blobs():
    """Two well-separated 2D clusters, so K-Means correctness is unambiguous."""
    rng = np.random.default_rng(42)
    cluster_a = rng.normal(loc=[0, 0], scale=0.3, size=(30, 2))
    cluster_b = rng.normal(loc=[10, 10], scale=0.3, size=(30, 2))
    return np.vstack([cluster_a, cluster_b])


# ---------- A2 (Lab 03): Encoding ----------

class TestLabelEncode:
    def test_own(self, sample_series):
        encoded, mapping = own.label_encode(sample_series)
        assert set(mapping.keys()) == {"A", "B", "C"}
        assert len(encoded) == len(sample_series)
        assert encoded.iloc[0] == mapping["A"]

    def test_ai(self, sample_series):
        encoded, mapping = ai.label_encode(sample_series)
        assert set(mapping.keys()) == {"A", "B", "C"}
        assert len(encoded) == len(sample_series)
        assert encoded.iloc[0] == mapping["A"]

    def test_own_vs_ai_agree_on_category_count(self, sample_series):
        _, map_own = own.label_encode(sample_series)
        _, map_ai = ai.label_encode(sample_series)
        assert len(map_own) == len(map_ai) == 3


class TestOneHotEncode:
    def test_own(self, sample_df):
        result = own.one_hot_encode(sample_df, "status")
        assert "status" not in result.columns
        assert "status_single" in result.columns
        assert result["status_single"].sum() == 3

    def test_ai(self, sample_df):
        result = ai.one_hot_encode(sample_df, "status")
        assert "status" not in result.columns
        assert "status_single" in result.columns
        assert result["status_single"].sum() == 3


# ---------- A4/A6 (Lab 03): Minkowski distance ----------

class TestMinkowski:
    @pytest.mark.parametrize("p", [1, 2, 3, 5, 10])
    def test_own_matches_scipy(self, sample_vectors, p):
        v1, v2 = sample_vectors
        assert own.custom_minkowski(v1, v2, p) == pytest.approx(scipy_minkowski(v1, v2, p), rel=1e-6)

    @pytest.mark.parametrize("p", [1, 2, 3, 5, 10])
    def test_ai_matches_scipy(self, sample_vectors, p):
        v1, v2 = sample_vectors
        assert ai.custom_minkowski(v1, v2, p) == pytest.approx(scipy_minkowski(v1, v2, p), rel=1e-6)

    def test_ai_distance_matrix_matches_pairwise(self, sample_matrix):
        centroids = sample_matrix[:3]
        dm = ai.minkowski_distance_matrix(sample_matrix, centroids, p=2)
        assert dm.shape == (sample_matrix.shape[0], 3)
        # spot-check one entry against the scalar function
        expected = own.custom_minkowski(sample_matrix[5], centroids[1], p=2)
        assert dm[5, 1] == pytest.approx(expected, rel=1e-6)


# ---------- A7 (Lab 03): Dot product & norm ----------

class TestVectorOps:
    def test_own_dot_matches_numpy(self, sample_vectors):
        v1, v2 = sample_vectors
        assert own.custom_dot_product(v1, v2) == pytest.approx(np.dot(v1, v2))

    def test_ai_dot_matches_numpy(self, sample_vectors):
        v1, v2 = sample_vectors
        assert ai.custom_dot_product(v1, v2) == pytest.approx(np.dot(v1, v2))

    def test_own_norm_matches_numpy(self, sample_vectors):
        v1, _ = sample_vectors
        assert own.custom_vector_length(v1) == pytest.approx(np.linalg.norm(v1))

    def test_ai_norm_matches_numpy(self, sample_vectors):
        v1, _ = sample_vectors
        assert ai.custom_vector_length(v1) == pytest.approx(np.linalg.norm(v1))


# ---------- A8/A9 (Lab 03): Mean, variance, std ----------

class TestStats:
    def test_own_matches_numpy(self, sample_matrix):
        col = sample_matrix[:, 0]
        mean, var, std = own.custom_mean_var_std(col)
        assert mean == pytest.approx(np.mean(col))
        assert var == pytest.approx(np.var(col))
        assert std == pytest.approx(np.std(col))

    def test_ai_matches_numpy(self, sample_matrix):
        col = sample_matrix[:, 0]
        mean, var, std = ai.custom_mean_var_std(col)
        assert mean == pytest.approx(np.mean(col))
        assert var == pytest.approx(np.var(col))
        assert std == pytest.approx(np.std(col))

    def test_own_matrix_stats_matches_numpy(self, sample_matrix):
        means, stds = own.custom_matrix_stats(sample_matrix)
        assert means == pytest.approx(np.mean(sample_matrix, axis=0))
        assert stds == pytest.approx(np.std(sample_matrix, axis=0))

    def test_ai_matrix_stats_matches_numpy(self, sample_matrix):
        means, stds = ai.custom_matrix_stats(sample_matrix)
        assert means == pytest.approx(np.mean(sample_matrix, axis=0))
        assert stds == pytest.approx(np.std(sample_matrix, axis=0))


# ---------- A11 (Lab 03): K-Means ----------

class TestKMeans:
    def test_own_finds_two_separated_clusters(self, separable_blobs):
        centroids, labels = own.custom_kmeans(separable_blobs, k=2, max_iters=50)
        assert centroids.shape == (2, 2)
        # the two clusters should be assigned different labels internally-consistently
        assert len(np.unique(labels[:30])) == 1
        assert len(np.unique(labels[30:])) == 1
        assert labels[0] != labels[30]

    def test_ai_finds_two_separated_clusters(self, separable_blobs):
        centroids, labels = ai.custom_kmeans(separable_blobs, k=2, max_iters=50)
        assert centroids.shape == (2, 2)
        assert len(np.unique(labels[:30])) == 1
        assert len(np.unique(labels[30:])) == 1
        assert labels[0] != labels[30]

    def test_own_and_ai_agree_on_cluster_structure(self, separable_blobs):
        """Both versions should converge to the same two centroids (up to label
        ordering), even though internal implementation differs (loop vs vectorized)."""
        c_own, _ = own.custom_kmeans(separable_blobs, k=2, max_iters=50, random_state=0)
        c_ai, _ = ai.custom_kmeans(separable_blobs, k=2, max_iters=50, random_state=0)

        c_own_sorted = c_own[np.argsort(c_own[:, 0])]
        c_ai_sorted = c_ai[np.argsort(c_ai[:, 0])]
        assert c_own_sorted == pytest.approx(c_ai_sorted, abs=0.5)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
