# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A4: Minkowski Distance (AI-generated version)

import pandas as pd
import numpy as np


def minkowski_distance(point1, point2, p):
    distance = sum(abs(a - b) ** p for a, b in zip(point1, point2))
    return distance ** (1 / p)


if __name__ == "__main__":
    file_path = "Lab Session Data (1).xlsx"
    dataset = pd.read_excel(file_path, sheet_name="marketing_campaign")

    numeric_data = dataset.select_dtypes(include=[np.number])
    numeric_data = numeric_data.dropna(axis=1)
    numeric_data = numeric_data.dropna()

    print("Numeric Dataset Shape:")
    print(numeric_data.shape)

    point1 = numeric_data.iloc[0].values
    point2 = numeric_data.iloc[1].values

    print("\nFeature Vector 1:")
    print(point1)
    print("\nFeature Vector 2:")
    print(point2)

    euclidean = minkowski_distance(point1, point2, 2)
    manhattan = minkowski_distance(point1, point2, 1)

    print("\nEuclidean Distance (p = 2):", euclidean)
    print("Manhattan Distance (p = 1):", manhattan)
