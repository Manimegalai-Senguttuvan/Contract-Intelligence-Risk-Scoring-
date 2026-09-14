import pandas as pd
import json
from sklearn.model_selection import train_test_split

input_file = "dataset/raw/cuad_clean.csv"
output_folder = "dataset/processed"

df = pd.read_csv(input_file)

# Remove missing values
df = df.dropna(subset=["contract_id", "clause_type", "clause_text"])

# Convert to string
df["contract_id"] = df["contract_id"].astype(str)
df["clause_type"] = df["clause_type"].astype(str)
df["clause_text"] = df["clause_text"].astype(str)

# Remove completely duplicated rows
df = df.drop_duplicates(
    subset=["contract_id", "clause_type", "clause_text"]
)

print("Total rows after cleaning:", len(df))

# Create label mapping
labels = sorted(df["clause_type"].unique())

label2id = {
    label: i
    for i, label in enumerate(labels)
}

id2label = {
    str(i): label
    for label, i in label2id.items()
}

df["label"] = df["clause_type"].map(label2id)

# Get unique contracts
contracts = df["contract_id"].unique()

print("Unique contracts:", len(contracts))
print("Number of labels:", len(labels))

# Split contracts: 80% train, 20% temporary
train_contracts, temp_contracts = train_test_split(
    contracts,
    test_size=0.20,
    random_state=42
)

# Split remaining contracts: 10% validation, 10% test
validation_contracts, test_contracts = train_test_split(
    temp_contracts,
    test_size=0.50,
    random_state=42
)

# Create datasets
train = df[df["contract_id"].isin(train_contracts)]
validation = df[df["contract_id"].isin(validation_contracts)]
test = df[df["contract_id"].isin(test_contracts)]

print("\nDataset split:")
print("Train:", len(train))
print("Validation:", len(validation))
print("Test:", len(test))

# Keep only useful fields
train_data = train[
    ["contract_id", "clause_text", "clause_type", "label"]
]

validation_data = validation[
    ["contract_id", "clause_text", "clause_type", "label"]
]

test_data = test[
    ["contract_id", "clause_text", "clause_type", "label"]
]

# Save JSON files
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

# Save labels
with open(
    f"{output_folder}/labels.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            "label2id": label2id,
            "id2label": id2label
        },
        f,
        indent=2,
        ensure_ascii=False
    )

print("\nDataset created successfully!")