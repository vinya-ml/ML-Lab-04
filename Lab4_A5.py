# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A5: Minkowski Distance vs p (AI-generated version)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def minkowski_distance(vector1, vector2, p):
    distance = sum(abs(a - b) ** p for a, b in zip(vector1, vector2))
    return distance ** (1 / p)


if __name__ == "__main__":
    file_path = "Lab Session Data (1).xlsx"
    marketing = pd.read_excel(file_path, sheet_name="marketing_campaign")

    numeric_data = marketing.select_dtypes(include=np.number)
    vector1 = numeric_data.iloc[0].values
    vector2 = numeric_data.iloc[1].values

    p_values = []
    distances = []

    for p in range(1, 11):
        distance = minkowski_distance(vector1, vector2, p)
        p_values.append(p)
        distances.append(distance)
        print(f"p = {p}   Distance = {distance}")

    plt.figure(figsize=(8, 5))
    plt.plot(p_values, distances, marker="o")
    plt.xlabel("Value of p")
    plt.ylabel("Minkowski Distance")
    plt.title("Minkowski Distance vs p")
    plt.grid(True)
    plt.savefig("A5_minkowski_vs_p.png", dpi=150)
    plt.show()
