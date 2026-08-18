# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A6: Compare Minkowski with SciPy (AI-generated version)

import pandas as pd
import numpy as np
from scipy.spatial.distance import minkowski


def my_minkowski(vector1, vector2, p):
    distance = sum(abs(a - b) ** p for a, b in zip(vector1, vector2))
    return distance ** (1 / p)


if __name__ == "__main__":
    file_path = "Lab Session Data (1).xlsx"
    marketing = pd.read_excel(file_path, sheet_name="marketing_campaign")

    numeric_data = marketing.select_dtypes(include=np.number)
    vector1 = numeric_data.iloc[0].values
    vector2 = numeric_data.iloc[1].values

    print("=" * 60)
    print("Comparison of Distances")
    print("=" * 60)

    for p in range(1, 6):
        my_distance = my_minkowski(vector1, vector2, p)
        scipy_distance = minkowski(vector1, vector2, p)

        print(f"\np = {p}")
        print("Own Function   :", my_distance)
        print("SciPy Function :", scipy_distance)
