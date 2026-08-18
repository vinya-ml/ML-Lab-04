# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A7: Dot Product and Euclidean Norm (AI-generated version)

import pandas as pd
import numpy as np
import math


def dot_product(vector1, vector2):
    result = 0
    for i in range(len(vector1)):
        result += vector1[i] * vector2[i]
    return result


def euclidean_norm(vector):
    total = 0
    for value in vector:
        total += value ** 2
    return total ** 0.5


if __name__ == "__main__":
    file_path = "Lab Session Data (1).xlsx"
    marketing = pd.read_excel(file_path, sheet_name="marketing_campaign")

    numeric_data = marketing.select_dtypes(include=np.number)
    vector1 = numeric_data.iloc[0].values
    vector2 = numeric_data.iloc[1].values

    dot = dot_product(vector1, vector2)
    norm1 = euclidean_norm(vector1)
    norm2 = euclidean_norm(vector2)

    print("Dot Product =", dot)
    print("Euclidean Norm of Vector 1 =", norm1)
    print("Euclidean Norm of Vector 2 =", norm2)
