import json
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TOKENIZED_FOLDER = PROJECT_ROOT / "dataset" / "tokenized"
MODEL_FOLDER = PROJECT_ROOT / "models" / "legal_roberta_clause_classifier"

MODEL_NAME = "saibo/legal-roberta-base"

BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 8
EPOCHS = 3
LEARNING_RATE = 2e-5


def main():

    print("=" * 60)
    print("Legal-RoBERTa Multi-Label Clause Classification Training")
    print("=" * 60)

    print("\nProject folder:")
    print(PROJECT_ROOT)

    # -------------------------------------------------
    # LOAD TOKENIZED DATASETS
    # -------------------------------------------------

    print("\nLoading tokenized datasets...")

    train_dataset = load_from_disk(
        str(TOKENIZED_FOLDER / "train")
    )

    validation_dataset = load_from_disk(
        str(TOKENIZED_FOLDER / "validation")
    )

    test_dataset = load_from_disk(
        str(TOKENIZED_FOLDER / "test")
    )

    print("Train:", len(train_dataset))
    print("Validation:", len(validation_dataset))
    print("Test:", len(test_dataset))

    # -------------------------------------------------
    # CHECK LABEL FORMAT
    # -------------------------------------------------

    print("\nChecking label format...")

    print(
        "Label type:",
        train_dataset.features["labels"]
    )

    print(
        "Number of labels in first sample:",
        len(train_dataset[0]["labels"])
    )

    print(
        "Label dtype:",
        train_dataset[0]["labels"].dtype
    )

    # -------------------------------------------------
    # LOAD LABEL CONFIGURATION
    # -------------------------------------------------

    print("\nLoading label configuration...")

    with open(
        TOKENIZED_FOLDER / "config.json",
        "r",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    label2id = config["label2id"]

    id2label = {
        int(key): value
        for key, value in config["id2label"].items()
    }

    num_labels = len(label2id)

    print("Number of labels:", num_labels)

    # -------------------------------------------------
    # LOAD LEGAL-ROBERTA MODEL
    # -------------------------------------------------

    print("\nLoading Legal-RoBERTa model...")

    model = AutoModelForSequenceClassification.from_pretrained(

        MODEL_NAME,

        num_labels=num_labels,

        label2id=label2id,

        id2label=id2label,

        problem_type="multi_label_classification"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Training device:", device)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # -------------------------------------------------
    # TRAINING ARGUMENTS
    # -------------------------------------------------

    print("\nCreating training arguments...")

    training_args = TrainingArguments(

        output_dir=str(
            MODEL_FOLDER / "checkpoints"
        ),

        num_train_epochs=EPOCHS,

        per_device_train_batch_size=BATCH_SIZE,

        per_device_eval_batch_size=BATCH_SIZE,

        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        learning_rate=LEARNING_RATE,

        fp16=torch.cuda.is_available(),

        eval_strategy="epoch",

        save_strategy="epoch",

        logging_steps=50,

        load_best_model_at_end=True,

        metric_for_best_model="eval_loss",

        greater_is_better=False,

        report_to="none",

        save_total_limit=2,

        remove_unused_columns=False
    )

    # -------------------------------------------------
    # CREATE TRAINER
    # -------------------------------------------------

    print("\nCreating Trainer...")

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset
    )

    # -------------------------------------------------
    # START TRAINING
    # -------------------------------------------------

    print("\n" + "=" * 60)

    print("Starting training...")

    print("=" * 60)

    trainer.train()

    # -------------------------------------------------
    # SAVE MODEL
    # -------------------------------------------------

    print("\nTraining completed!")

    print("\nSaving final model...")

    MODEL_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    trainer.save_model(
        str(MODEL_FOLDER)
    )

    print("\nModel saved to:")

    print(MODEL_FOLDER)

    # -------------------------------------------------
    # EVALUATE
    # -------------------------------------------------

    print("\nEvaluating on test dataset...")

    results = trainer.evaluate(
        test_dataset
    )

    print("\nTest results:")

    for key, value in results.items():

        print(
            f"{key}: {value}"
        )

    print("\n" + "=" * 60)

    print(
        "Training pipeline completed successfully!"
    )

    print("=" * 60)


if __name__ == "__main__":

    main()