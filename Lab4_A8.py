# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A8: Mean, Variance, Std Dev (AI-generated version)

import pandas as pd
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

    income = marketing["Income"].dropna().tolist()

    mean = calculate_mean(income)
    variance = calculate_variance(income)
    std = calculate_std(income)

    print("Mean =", mean)
    print("Variance =", variance)
    print("Standard Deviation =", std)
