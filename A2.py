# AI Tool Used: Claude (Anthropic)
# Lab 04 - A2: Unit Tests for all Lab 03 questions

import numpy as np
import pandas as pd
import pytest
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Lab4_A1 import study_dataset, identify_feature_types
from Lab4_A2 import label_encode, one_hot_encode
from Lab4_A4 import minkowski_distance
from Lab4_A7 import dot_product, euclidean_norm
from Lab4_A8 import calculate_mean, calculate_variance, calculate_std
from Lab4_A11 import euclidean_distance, kmeans


# ============================================================================
# Tests for A1: Dataset Analysis
# ============================================================================

class TestA1DatasetAnalysis:
    def test_study_dataset_returns_dataframe(self):
        result = study_dataset("Lab Session Data (1).xlsx")
        assert isinstance(result, pd.DataFrame)

    def test_study_dataset_not_empty(self):
        result = study_dataset("Lab Session Data (1).xlsx")
        assert len(result) > 0

    def test_identify_feature_types_runs(self):
        data = study_dataset("Lab Session Data (1).xlsx")
        identify_feature_types(data)


# ============================================================================
# Tests for A2/A3: Encoding
# ============================================================================

class TestA2Encoding:
    def test_label_encode_returns_tuple(self):
        df = pd.DataFrame({'Cat': ['A', 'B', 'C', 'A']})
        result = label_encode(df, 'Cat')
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_label_encode_mapping(self):
        df = pd.DataFrame({'Cat': ['X', 'Y', 'Z']})
        _, mapping = label_encode(df, 'Cat')
        assert mapping == {'X': 0, 'Y': 1, 'Z': 2}

    def test_label_encode_values(self):
        df = pd.DataFrame({'Cat': ['A', 'B', 'A', 'C']})
        encoded, _ = label_encode(df, 'Cat')
        assert list(encoded['Cat']) == [0, 1, 0, 2]

    def test_one_hot_encode_creates_columns(self):
        df = pd.DataFrame({'Color': ['Red', 'Blue', 'Green']})
        result = one_hot_encode(df, 'Color')
        assert 'Color_Red' in result.columns
        assert 'Color_Blue' in result.columns
        assert 'Color_Green' in result.columns

    def test_one_hot_encode_values(self):
        df = pd.DataFrame({'Color': ['Red', 'Blue', 'Red']})
        result = one_hot_encode(df, 'Color')
        assert result['Color_Red'].tolist() == [1, 0, 1]
        assert result['Color_Blue'].tolist() == [0, 1, 0]


# ============================================================================
# Tests for A4/A5/A6: Minkowski Distance
# ============================================================================

class TestA4Minkowski:
    def test_manhattan_distance(self):
        p1 = np.array([0, 0])
        p2 = np.array([3, 4])
        assert minkowski_distance(p1, p2, 1) == 7

    def test_euclidean_distance(self):
        p1 = np.array([0, 0])
        p2 = np.array([3, 4])
        assert minkowski_distance(p1, p2, 2) == 5.0

    def test_same_point_zero(self):
        p1 = np.array([5, 5, 5])
        p2 = np.array([5, 5, 5])
        assert minkowski_distance(p1, p2, 2) == 0.0

    def test_known_distance(self):
        p1 = np.array([1, 2, 3])
        p2 = np.array([4, 6, 3])
        assert minkowski_distance(p1, p2, 1) == 7
        assert minkowski_distance(p1, p2, 2) == 5.0


# ============================================================================
# Tests for A7: Dot Product and Norm
# ============================================================================

class TestA7DotProductNorm:
    def test_dot_product_basic(self):
        v1 = np.array([1, 2, 3])
        v2 = np.array([4, 5, 6])
        assert dot_product(v1, v2) == 32

    def test_dot_product_orthogonal(self):
        v1 = np.array([1, 0])
        v2 = np.array([0, 1])
        assert dot_product(v1, v2) == 0

    def test_euclidean_norm_basic(self):
        v = np.array([3, 4])
        assert euclidean_norm(v) == 5.0

    def test_euclidean_norm_unit(self):
        v = np.array([1, 0, 0])
        assert abs(euclidean_norm(v) - 1.0) < 1e-10


# ============================================================================
# Tests for A8/A9: Statistics
# ============================================================================

class TestA8Statistics:
    def test_calculate_mean(self):
        assert calculate_mean([1, 2, 3, 4, 5]) == 3.0

    def test_calculate_mean_single(self):
        assert calculate_mean([5]) == 5

    def test_calculate_variance(self):
        assert abs(calculate_variance([1, 2, 3, 4, 5]) - 2.0) < 1e-10

    def test_calculate_variance_identical(self):
        assert calculate_variance([5, 5, 5, 5]) == 0.0

    def test_calculate_std(self):
        assert abs(calculate_std([1, 2, 3, 4, 5]) - math.sqrt(2)) < 1e-10

    def test_compare_with_numpy(self):
        values = [10, 20, 30, 40, 50]
        assert abs(calculate_mean(values) - np.mean(values)) < 1e-10
        assert abs(calculate_variance(values) - np.var(values)) < 1e-10
        assert abs(calculate_std(values) - np.std(values)) < 1e-10


# ============================================================================
# Tests for A11: K-Means
# ============================================================================

class TestA11KMeans:
    def test_euclidean_distance_same_point(self):
        p = np.array([1, 2, 3])
        assert euclidean_distance(p, p) == 0.0

    def test_euclidean_distance_known(self):
        p1 = np.array([0, 0])
        p2 = np.array([3, 4])
        assert euclidean_distance(p1, p2) == 5.0

    def test_kmeans_returns_correct_types(self):
        data = np.random.rand(50, 2)
        clusters, centroids = kmeans(data, k=2)
        assert isinstance(clusters, np.ndarray)
        assert isinstance(centroids, np.ndarray)

    def test_kmeans_cluster_assignments(self):
        data = np.random.rand(100, 2)
        clusters, _ = kmeans(data, k=3)
        assert len(clusters) == 100
        assert all(0 <= c < 3 for c in clusters)

    def test_kmeans_centroids_shape(self):
        data = np.random.rand(100, 3)
        _, centroids = kmeans(data, k=4)
        assert centroids.shape == (4, 3)

    def test_kmeans_known_clusters(self):
        np.random.seed(42)
        c1 = np.random.rand(20, 2) + np.array([0, 0])
        c2 = np.random.rand(20, 2) + np.array([10, 10])
        c3 = np.random.rand(20, 2) + np.array([20, 20])
        data = np.vstack([c1, c2, c3])

        clusters, centroids = kmeans(data, k=3)

        expected = np.array([[0.5, 0.5], [10.5, 10.5], [20.5, 20.5]])
        for exp in expected:
            distances = [np.linalg.norm(c - exp) for c in centroids]
            assert min(distances) < 1.5


# ============================================================================
# Tests for Lab 03 Original Implementations
# ============================================================================

class TestLab03Original:
    def test_lab03_minkowski(self):
        def minkowski_lab03(p1, p2, p):
            return sum(abs(a - b) ** p for a, b in zip(p1, p2)) ** (1 / p)
        assert minkowski_lab03(np.array([0, 0]), np.array([3, 4]), 2) == 5.0

    def test_lab03_dot_product(self):
        def dot_lab03(v1, v2):
            return sum(a * b for a, b in zip(v1, v2))
        assert dot_lab03(np.array([1, 2, 3]), np.array([4, 5, 6])) == 32

    def test_lab03_norm(self):
        def norm_lab03(v):
            return math.sqrt(sum(x ** 2 for x in v))
        assert norm_lab03(np.array([3, 4])) == 5.0

    def test_lab03_mean(self):
        assert sum([1, 2, 3, 4, 5]) / 5 == 3.0

    def test_lab03_variance(self):
        values = [1, 2, 3, 4, 5]
        m = sum(values) / len(values)
        var = sum((x - m) ** 2 for x in values) / len(values)
        assert abs(var - 2.0) < 1e-10

    def test_lab03_std(self):
        values = [1, 2, 3, 4, 5]
        m = sum(values) / len(values)
        var = sum((x - m) ** 2 for x in values) / len(values)
        assert abs(math.sqrt(var) - math.sqrt(2)) < 1e-10

    def test_lab03_kmeans(self):
        def kmeans_lab03(data, k=3, max_iter=100):
            centroids = data[:k].copy()
            for _ in range(max_iter):
                clusters = np.array([np.argmin([np.sqrt(np.sum((p - c) ** 2)) for c in centroids]) for p in data])
                new_cents = []
                for i in range(k):
                    cp = data[clusters == i]
                    new_cents.append(np.mean(cp, axis=0) if len(cp) > 0 else centroids[i])
                new_cents = np.array(new_cents)
                if np.allclose(centroids, new_cents):
                    break
                centroids = new_cents
            return clusters, centroids

        data = np.random.rand(50, 2)
        clusters, centroids = kmeans_lab03(data, k=2)
        assert len(clusters) == 50
        assert centroids.shape == (2, 2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
