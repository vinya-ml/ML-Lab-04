# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A2: Label & One-Hot Encoding (AI-generated version)

import pandas as pd


def label_encode(data, column):
    unique_values = data[column].unique()
    mapping = {value: index for index, value in enumerate(unique_values)}
    encoded_data = data.copy()
    encoded_data[column] = encoded_data[column].map(mapping)
    return encoded_data, mapping


def one_hot_encode(data, column):
    return pd.get_dummies(data, columns=[column], dtype=int)


if __name__ == "__main__":
    file_path = "Lab Session Data (1).xlsx"
    marketing = pd.read_excel(file_path, sheet_name="marketing_campaign")

    label_data, mapping = label_encode(marketing, "Education")
    print("Label Encoding Mapping\n")
    print(mapping)
    print("\n")
    print(label_data.head())
    print("\n")

    onehot_data = one_hot_encode(marketing, "Marital_Status")
    print(onehot_data.head())
