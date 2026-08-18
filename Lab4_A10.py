# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A10: Histogram of Income (AI-generated version)

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


if __name__ == "__main__":
    file_path = "Lab Session Data (1).xlsx"
    marketing = pd.read_excel(file_path, sheet_name="marketing_campaign")

    income = marketing["Income"].dropna()

    plt.figure(figsize=(8, 5))
    plt.hist(income, bins=20, edgecolor="black")
    plt.title("Histogram of Income")
    plt.xlabel("Income")
    plt.ylabel("Frequency")
    plt.grid(True)
    plt.savefig("A10_histogram.png", dpi=150)
    plt.show()
