# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A3: Encoding Shape Comparison (AI-generated version)

import pandas as pd


def label_encode(data, column):
    unique_values = data[column].unique()
    mapping = {value: index for index, value in enumerate(unique_values)}
    data[column] = data[column].map(mapping)
    return data


def one_hot_encode(data, column):
    return pd.get_dummies(data, columns=[column], dtype=int)


if __name__ == "__main__":
    file_path = "Lab Session Data (1).xlsx"
    marketing = pd.read_excel(file_path, sheet_name="marketing_campaign")

    print("Original Shape")
    print(marketing.shape)

    marketing = label_encode(marketing, "Education")
    marketing = one_hot_encode(marketing, "Marital_Status")

    print("\nEncoded Shape")
    print(marketing.shape)
