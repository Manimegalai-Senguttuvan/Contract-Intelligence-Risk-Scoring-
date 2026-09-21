import json
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer


# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_FOLDER = PROJECT_ROOT / "dataset" / "processed"
OUTPUT_FOLDER = PROJECT_ROOT / "dataset" / "tokenized"


# --------------------------------------------------
# Model / Tokenizer
# --------------------------------------------------

MODEL_NAME = "nlpaueb/legal-bert-base-uncased"

MAX_LENGTH = 256


# --------------------------------------------------
# Load JSON file
# --------------------------------------------------

def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Project folder:")
    print(PROJECT_ROOT)

    print("\nLoading datasets...")

    train_data = load_json(DATASET_FOLDER / "train.json")
    validation_data = load_json(DATASET_FOLDER / "validation.json")
    test_data = load_json(DATASET_FOLDER / "test.json")

    print("Train examples:", len(train_data))
    print("Validation examples:", len(validation_data))
    print("Test examples:", len(test_data))


    # --------------------------------------------------
    # Load labels
    # --------------------------------------------------

    labels_data = load_json(DATASET_FOLDER / "labels.json")

    label2id = labels_data["label2id"]
    id2label = labels_data["id2label"]

    print("\nNumber of labels:", len(label2id))


    # --------------------------------------------------
    # Convert JSON → Hugging Face Dataset
    # --------------------------------------------------

    train_dataset = Dataset.from_list(train_data)
    validation_dataset = Dataset.from_list(validation_data)
    test_dataset = Dataset.from_list(test_data)


    print("\nHugging Face datasets created.")


    # --------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------

    print("\nLoading tokenizer:", MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Tokenizer loaded successfully.")


    # --------------------------------------------------
    # Tokenization function
    # --------------------------------------------------

    def tokenize_function(examples):

        return tokenizer(
            examples["clause_text"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH
        )


    # --------------------------------------------------
    # Tokenize datasets
    # --------------------------------------------------

    print("\nTokenizing training dataset...")

    train_tokenized = train_dataset.map(
        tokenize_function,
        batched=True
    )

    print("Training tokenization completed.")


    print("\nTokenizing validation dataset...")

    validation_tokenized = validation_dataset.map(
        tokenize_function,
        batched=True
    )

    print("Validation tokenization completed.")


    print("\nTokenizing test dataset...")

    test_tokenized = test_dataset.map(
        tokenize_function,
        batched=True
    )

    print("Test tokenization completed.")


    # --------------------------------------------------
    # Rename label column
    # --------------------------------------------------

    train_tokenized = train_tokenized.rename_column(
        "label",
        "labels"
    )

    validation_tokenized = validation_tokenized.rename_column(
        "label",
        "labels"
    )

    test_tokenized = test_tokenized.rename_column(
        "label",
        "labels"
    )


    # --------------------------------------------------
    # Remove unnecessary columns
    # --------------------------------------------------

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


    # --------------------------------------------------
    # Set PyTorch format
    # --------------------------------------------------

    train_tokenized.set_format("torch")

    validation_tokenized.set_format("torch")

    test_tokenized.set_format("torch")


    # --------------------------------------------------
    # Create output folder
    # --------------------------------------------------

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------
    # Save tokenized datasets
    # --------------------------------------------------

    print("\nSaving tokenized datasets...")

    train_tokenized.save_to_disk(
        str(OUTPUT_FOLDER / "train")
    )

    validation_tokenized.save_to_disk(
        str(OUTPUT_FOLDER / "validation")
    )

    test_tokenized.save_to_disk(
        str(OUTPUT_FOLDER / "test")
    )


    # --------------------------------------------------
    # Save tokenizer
    # --------------------------------------------------

    tokenizer.save_pretrained(
        str(OUTPUT_FOLDER / "tokenizer")
    )


    # --------------------------------------------------
    # Save model configuration
    # --------------------------------------------------

    config = {
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "num_labels": len(label2id),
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


    # --------------------------------------------------
    # Display sample
    # --------------------------------------------------

    print("\n----------------------------------------")
    print("Tokenization completed successfully!")
    print("----------------------------------------")

    print("\nTrain dataset:")
    print(train_tokenized)

    print("\nValidation dataset:")
    print(validation_tokenized)

    print("\nTest dataset:")
    print(test_tokenized)

    print("\nSample tokenized data:")

    print(
        train_tokenized[0]
    )

    print("\nSaved to:")
    print(OUTPUT_FOLDER)


# --------------------------------------------------
# Run
# --------------------------------------------------

if __name__ == "__main__":
    main()
