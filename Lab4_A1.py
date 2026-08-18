# AI Tool Used: Claude (Anthropic)
# Lab 04 - Question A1: Dataset Analysis (AI-generated version)

import pandas as pd


def study_dataset(file_path):
    data = pd.read_excel(file_path)

    print("First Five Records:\n")
    print(data.head())

    print("\nDataset Shape:")
    print(data.shape)

    print("\nColumn Names:")
    print(data.columns.tolist())

    print("\nData Types:")
    print(data.dtypes)

    print("\nMissing Values:")
    print(data.isnull().sum())

    return data


def identify_feature_types(data):
    print("\nFeature Type Analysis\n")

    for column in data.columns:
        dtype = data[column].dtype

        if dtype == 'object':
            feature_type = "Nominal"
        elif "date" in column.lower():
            feature_type = "Interval"
        elif pd.api.types.is_numeric_dtype(data[column]):
            feature_type = "Ratio"
        else:
            feature_type = "Unknown"

        print(f"{column:30} --> {feature_type}")


if __name__ == "__main__":
    file_path = "Lab Session Data (1).xlsx"
    dataset = study_dataset(file_path)
    identify_feature_types(dataset)
