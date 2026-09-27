import pandas as pd
import json
import os
from sklearn.model_selection import train_test_split

input_file = "dataset/raw/cuad_clean.csv"
output_folder = "dataset/processed"

df = pd.read_csv(input_file)

# --------------------------------------------------
# 1. HANDLE EMPTY VALUES
# --------------------------------------------------

df = df.where(pd.notna(df), None)

df["contract_id"] = df["contract_id"].apply(
    lambda x: str(x) if x is not None else None
)

df["clause_type"] = df["clause_type"].apply(
    lambda x: str(x) if x is not None else None
)

df["clause_text"] = df["clause_text"].apply(
    lambda x: str(x) if x is not None else None
)

print("Total rows after cleaning:", len(df))


# --------------------------------------------------
# 2. REMOVE EXACT DUPLICATES
# --------------------------------------------------

df = df.drop_duplicates(
    subset=[
        "contract_id",
        "clause_type",
        "clause_text",
        "answer_start",
        "answer_end"
    ]
)

print("Total rows after removing duplicates:", len(df))


# --------------------------------------------------
# 3. CREATE LABEL MAPPING
# --------------------------------------------------

labels = sorted(
    df.loc[
        df["clause_type"].notna(),
        "clause_type"
    ].unique()
)

label2id = {
    label: i
    for i, label in enumerate(labels)
}

id2label = {
    str(i): label
    for label, i in label2id.items()
}

num_labels = len(labels)

print("Unique contracts:", df["contract_id"].nunique())
print("Number of labels:", num_labels)


# --------------------------------------------------
# 4. REMOVE ROWS WITHOUT LABEL
# --------------------------------------------------

df = df[df["clause_type"].notna()].copy()


# --------------------------------------------------
# 5. GROUP SAME ANSWER SPANS
# --------------------------------------------------

group_columns = [
    "contract_id",
    "clause_text",
    "answer_start",
    "answer_end"
]

grouped = (
    df.groupby(group_columns, dropna=False)["clause_type"]
    .apply(list)
    .reset_index()
)

print("\nRows before multi-label grouping:", len(df))
print("Rows after multi-label grouping:", len(grouped))


# --------------------------------------------------
# 6. CREATE TRUE MULTI-LABEL VECTOR
# --------------------------------------------------

def create_label_vector(label_list):

    vector = [0] * num_labels

    for label in label_list:

        label_id = label2id.get(label)

        if label_id is not None:
            vector[label_id] = 1

    return vector


grouped["labels"] = grouped["clause_type"].apply(
    create_label_vector
)


# --------------------------------------------------
# 7. CHECK MULTI-LABEL DATA
# --------------------------------------------------

grouped["label_count"] = grouped["labels"].apply(
    lambda x: sum(x)
)

print("\nMulti-label statistics:")

print(
    "Samples with 1 label:",
    (grouped["label_count"] == 1).sum()
)

print(
    "Samples with multiple labels:",
    (grouped["label_count"] > 1).sum()
)

print(
    "Maximum labels in one sample:",
    grouped["label_count"].max()
)


# --------------------------------------------------
# 8. SHOW EXAMPLE MULTI-LABEL SAMPLE
# --------------------------------------------------

multi_label_samples = grouped[
    grouped["label_count"] > 1
]

if len(multi_label_samples) > 0:

    example = multi_label_samples.iloc[0]

    print("\nExample genuine multi-label sample:")

    print("Contract:", example["contract_id"])

    print("Clause:")
    print(example["clause_text"])

    print("\nLabels:")
    print(example["clause_type"])

    print("\nVector:")
    print(example["labels"])

else:

    print(
        "\nWARNING: No genuine multi-label samples were found."
    )


# --------------------------------------------------
# 9. GET UNIQUE CONTRACTS
# --------------------------------------------------

contracts = (
    grouped["contract_id"]
    .dropna()
    .unique()
    .tolist()
)

print(
    "\nTotal contracts available for splitting:",
    len(contracts)
)


# --------------------------------------------------
# 10. SPLIT BY CONTRACT
# --------------------------------------------------

train_contracts, temp_contracts = train_test_split(
    contracts,
    test_size=0.20,
    random_state=42
)

validation_contracts, test_contracts = train_test_split(
    temp_contracts,
    test_size=0.50,
    random_state=42
)


# --------------------------------------------------
# 11. CREATE DATASETS
# --------------------------------------------------

train = grouped[
    grouped["contract_id"].isin(train_contracts)
]

validation = grouped[
    grouped["contract_id"].isin(validation_contracts)
]

test = grouped[
    grouped["contract_id"].isin(test_contracts)
]

print("\nDataset split:")

print("Train:", len(train))
print("Validation:", len(validation))
print("Test:", len(test))


# --------------------------------------------------
# 12. SELECT USEFUL COLUMNS
# --------------------------------------------------

train_data = train[
    [
        "contract_id",
        "clause_text",
        "clause_type",
        "labels"
    ]
]

validation_data = validation[
    [
        "contract_id",
        "clause_text",
        "clause_type",
        "labels"
    ]
]

test_data = test[
    [
        "contract_id",
        "clause_text",
        "clause_type",
        "labels"
    ]
]


# --------------------------------------------------
# 13. CREATE OUTPUT FOLDER
# --------------------------------------------------

os.makedirs(
    output_folder,
    exist_ok=True
)


# --------------------------------------------------
# 14. SAVE JSON FILES
# --------------------------------------------------

train_data.to_json(
    f"{output_folder}/train.json",
    orient="records",
    indent=2,
    force_ascii=False
)

validation_data.to_json(
    f"{output_folder}/validation.json",
    orient="records",
    indent=2,
    force_ascii=False
)

test_data.to_json(
    f"{output_folder}/test.json",
    orient="records",
    indent=2,
    force_ascii=False
)


# --------------------------------------------------
# 15. SAVE LABEL MAPPING
# --------------------------------------------------

with open(
    f"{output_folder}/labels.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            "label2id": label2id,
            "id2label": id2label,
            "num_labels": num_labels
        },
        f,
        indent=2,
        ensure_ascii=False
    )


# --------------------------------------------------
# 16. FINAL OUTPUT
# --------------------------------------------------

print("\nDataset created successfully!")

print("\nFiles created:")

print(
    f"{output_folder}/train.json"
)

print(
    f"{output_folder}/validation.json"
)

print(
    f"{output_folder}/test.json"
)

print(
    f"{output_folder}/labels.json"
)