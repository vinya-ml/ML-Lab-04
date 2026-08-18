# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A11: K-Means Clustering (AI-generated version)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((point1 - point2) ** 2))


def kmeans(data, k=3, max_iterations=100):
    centroids = data[:k].copy()

    for iteration in range(max_iterations):
        clusters = []
        for point in data:
            distances = []
            for centroid in centroids:
                distances.append(euclidean_distance(point, centroid))
            cluster = np.argmin(distances)
            clusters.append(cluster)

        clusters = np.array(clusters)

        new_centroids = []
        for i in range(k):
            cluster_points = data[clusters == i]
            if len(cluster_points) > 0:
                new_centroids.append(np.mean(cluster_points, axis=0))
            else:
                new_centroids.append(centroids[i])

        new_centroids = np.array(new_centroids)

        if np.allclose(centroids, new_centroids):
            break

        centroids = new_centroids

    return clusters, centroids


if __name__ == "__main__":
    file_path = "Lab Session Data (1).xlsx"
    marketing = pd.read_excel(file_path, sheet_name="marketing_campaign")

    data = marketing[["Income", "MntWines"]].dropna().values

    clusters, centroids = kmeans(data, k=3)

    plt.figure(figsize=(8, 6))
    plt.scatter(data[:, 0], data[:, 1], c=clusters)
    plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=200)
    plt.xlabel("Income")
    plt.ylabel("MntWines")
    plt.title("K-Means Clustering")
    plt.grid(True)
    plt.savefig("A11_kmeans.png", dpi=150)
    plt.show()
