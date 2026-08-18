# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A9: Compare Stats with NumPy (AI-generated version)

import pandas as pd
import numpy as np
import math


def calculate_mean(values):
    total = 0
    for value in values:
        total += value
    return total / len(values)


def calculate_variance(values):
    mean = calculate_mean(values)
    total = 0
    for value in values:
        total += (value - mean) ** 2
    return total / len(values)


def calculate_std(values):
    variance = calculate_variance(values)
    return math.sqrt(variance)


if __name__ == "__main__":
    file_path = "Lab Session Data (1).xlsx"
    marketing = pd.read_excel(file_path, sheet_name="marketing_campaign")

    income = marketing["Income"].dropna().values

    print("Using Own Functions")
    print("Mean :", calculate_mean(income))
    print("Variance :", calculate_variance(income))
    print("Standard Deviation :", calculate_std(income))

    print("\nUsing NumPy")
    print("Mean :", np.mean(income))
    print("Variance :", np.var(income))
    print("Standard Deviation :", np.std(income))
