import json
from pathlib import Path

from datasets import Dataset, Sequence, Value
from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FOLDER = PROJECT_ROOT / "dataset" / "processed"
OUTPUT_FOLDER = PROJECT_ROOT / "dataset" / "tokenized"

MODEL_NAME = "saibo/legal-roberta-base"

MAX_LENGTH = 256


def load_json(file_path):

    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def convert_labels(example):

    # Convert integer labels to float
    # Required for multi-label classification
    example["labels"] = [
        float(value)
        for value in example["labels"]
    ]

    return example


def main():

    print("=" * 60)
    print("Tokenizing CUAD Multi-Label Dataset")
    print("=" * 60)

    print("\nProject folder:")
    print(PROJECT_ROOT)

    # ----------------------------------------
    # LOAD JSON DATA
    # ----------------------------------------

    print("\nLoading processed datasets...")

    train_data = load_json(
        DATASET_FOLDER / "train.json"
    )

    validation_data = load_json(
        DATASET_FOLDER / "validation.json"
    )

    test_data = load_json(
        DATASET_FOLDER / "test.json"
    )

    print("Train examples:", len(train_data))
    print("Validation examples:", len(validation_data))
    print("Test examples:", len(test_data))

    # ----------------------------------------
    # LOAD LABEL CONFIGURATION
    # ----------------------------------------

    labels_data = load_json(
        DATASET_FOLDER / "labels.json"
    )

    label2id = labels_data["label2id"]
    id2label = labels_data["id2label"]

    num_labels = len(label2id)

    print("\nNumber of labels:", num_labels)

    # ----------------------------------------
    # CREATE HUGGING FACE DATASETS
    # ----------------------------------------

    train_dataset = Dataset.from_list(train_data)

    validation_dataset = Dataset.from_list(
        validation_data
    )

    test_dataset = Dataset.from_list(
        test_data
    )

    print("\nHugging Face datasets created.")

# ----------------------------------------
# CONVERT LABELS TO FLOAT
# ----------------------------------------

    print("\nConverting labels to float vectors...")

    train_dataset = train_dataset.map(
        convert_labels
    )

    validation_dataset = validation_dataset.map(
        convert_labels
    )

    test_dataset = test_dataset.map(
        convert_labels
    )

    # Convert labels to float32 vectors

    train_dataset = train_dataset.cast_column(
        "labels",
        Sequence(Value("float32"))
    )

    validation_dataset = validation_dataset.cast_column(
        "labels",
        Sequence(Value("float32"))
    )

    test_dataset = test_dataset.cast_column(
        "labels",
        Sequence(Value("float32"))
    )

    # ----------------------------------------
    # LOAD TOKENIZER
    # ----------------------------------------

    print(
        "\nLoading tokenizer:",
        MODEL_NAME
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("Tokenizer loaded successfully.")

    # ----------------------------------------
    # TOKENIZATION FUNCTION
    # ----------------------------------------

    def tokenize_function(examples):

        texts = [
            text if text is not None else ""
            for text in examples["clause_text"]
        ]

        return tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH
        )

    # ----------------------------------------
    # TOKENIZE TRAIN
    # ----------------------------------------

    print("\nTokenizing training dataset...")

    train_tokenized = train_dataset.map(
        tokenize_function,
        batched=True
    )

    print("Training tokenization completed.")

    # ----------------------------------------
    # TOKENIZE VALIDATION
    # ----------------------------------------

    print("\nTokenizing validation dataset...")

    validation_tokenized = validation_dataset.map(
        tokenize_function,
        batched=True
    )

    print("Validation tokenization completed.")

    # ----------------------------------------
    # TOKENIZE TEST
    # ----------------------------------------

    print("\nTokenizing test dataset...")

    test_tokenized = test_dataset.map(
        tokenize_function,
        batched=True
    )

    print("Test tokenization completed.")

    # ----------------------------------------
    # REMOVE UNUSED COLUMNS
    # ----------------------------------------

    columns_to_remove = [
        "contract_id",
        "clause_text",
        "clause_type"
    ]

    train_tokenized = train_tokenized.remove_columns(
        columns_to_remove
    )

    validation_tokenized = validation_tokenized.remove_columns(
        columns_to_remove
    )

    test_tokenized = test_tokenized.remove_columns(
        columns_to_remove
    )

    # ----------------------------------------
    # SET PYTORCH FORMAT
    # ----------------------------------------

    train_tokenized.set_format(
        type="torch"
    )

    validation_tokenized.set_format(
        type="torch"
    )

    test_tokenized.set_format(
        type="torch"
    )

    # ----------------------------------------
    # CREATE OUTPUT FOLDER
    # ----------------------------------------

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------
    # SAVE DATASETS
    # ----------------------------------------

    print("\nSaving tokenized datasets...")

    train_tokenized.save_to_disk(
        str(
            OUTPUT_FOLDER / "train"
        )
    )

    validation_tokenized.save_to_disk(
        str(
            OUTPUT_FOLDER / "validation"
        )
    )

    test_tokenized.save_to_disk(
        str(
            OUTPUT_FOLDER / "test"
        )
    )

    # ----------------------------------------
    # SAVE TOKENIZER
    # ----------------------------------------

    tokenizer.save_pretrained(
        str(
            OUTPUT_FOLDER / "tokenizer"
        )
    )

    # ----------------------------------------
    # SAVE CONFIG
    # ----------------------------------------

    config = {
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "num_labels": num_labels,
        "problem_type": "multi_label_classification",
        "label2id": label2id,
        "id2label": id2label
    }

    with open(
        OUTPUT_FOLDER / "config.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=2,
            ensure_ascii=False
        )

    # ----------------------------------------
    # FINAL CHECK
    # ----------------------------------------

    print("\n" + "=" * 60)
    print("Tokenization completed successfully!")
    print("=" * 60)

    print("\nTrain dataset:")
    print(train_tokenized)

    print("\nValidation dataset:")
    print(validation_tokenized)

    print("\nTest dataset:")
    print(test_tokenized)

    print("\nSample labels:")

    print(
        train_tokenized[0]["labels"]
    )

    print(
        "Number of labels:",
        len(train_tokenized[0]["labels"])
    )

    print("\nSaved to:")
    print(OUTPUT_FOLDER)


if __name__ == "__main__":
    main()