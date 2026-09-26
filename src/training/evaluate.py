import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from sklearn.metrics import (
    precision_recall_fscore_support,
    classification_report
)
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_FOLDER = (
    PROJECT_ROOT
    / "models"
    / "legal_roberta_clause_classifier"
)

TOKENIZED_FOLDER = (
    PROJECT_ROOT
    / "dataset"
    / "tokenized"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "output"
    / "evaluation"
)


# --------------------------------------------------
# LOAD CONFIGURATION
# --------------------------------------------------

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


# --------------------------------------------------
# LOAD TEST DATASET
# --------------------------------------------------

print("=" * 60)
print("Legal-RoBERTa Multi-Label Evaluation")
print("=" * 60)

print("\nLoading test dataset...")

test_dataset = load_from_disk(
    str(TOKENIZED_FOLDER / "test")
)

print("Test samples:", len(test_dataset))


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

print("\nLoading trained model...")

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_FOLDER)
)

print("Model loaded successfully.")
print("Number of labels:", num_labels)


# --------------------------------------------------
# CREATE TRAINER
# --------------------------------------------------

evaluation_args = TrainingArguments(
    output_dir=str(OUTPUT_FOLDER),
    per_device_eval_batch_size=4,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=evaluation_args
)


# --------------------------------------------------
# RUN PREDICTIONS
# --------------------------------------------------

print("\nRunning predictions...")

results = trainer.predict(test_dataset)

logits = results.predictions

if isinstance(logits, tuple):
    logits = logits[0]


# --------------------------------------------------
# SIGMOID
# --------------------------------------------------

probabilities = 1 / (
    1 + np.exp(-logits)
)


# --------------------------------------------------
# CONVERT TO BINARY PREDICTIONS
# --------------------------------------------------

threshold = 0.5

predictions = (
    probabilities >= threshold
).astype(int)


# --------------------------------------------------
# TRUE LABELS
# --------------------------------------------------

true_labels = np.array(
    test_dataset["labels"]
).astype(int)


# --------------------------------------------------
# MICRO METRICS
# --------------------------------------------------

micro_precision, micro_recall, micro_f1, _ = (
    precision_recall_fscore_support(
        true_labels,
        predictions,
        average="micro",
        zero_division=0
    )
)


# --------------------------------------------------
# MACRO METRICS
# --------------------------------------------------

macro_precision, macro_recall, macro_f1, _ = (
    precision_recall_fscore_support(
        true_labels,
        predictions,
        average="macro",
        zero_division=0
    )
)


# --------------------------------------------------
# EXACT MATCH
# --------------------------------------------------

exact_match = np.mean(
    np.all(
        true_labels == predictions,
        axis=1
    )
)


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("OVERALL RESULTS")
print("=" * 60)

print(
    f"\nMicro Precision : {micro_precision:.4f}"
)

print(
    f"Micro Recall    : {micro_recall:.4f}"
)

print(
    f"Micro F1        : {micro_f1:.4f}"
)

print(
    f"\nMacro Precision : {macro_precision:.4f}"
)

print(
    f"Macro Recall    : {macro_recall:.4f}"
)

print(
    f"Macro F1        : {macro_f1:.4f}"
)

print(
    f"\nExact Match     : {exact_match:.4f}"
)


# --------------------------------------------------
# PER-LABEL REPORT
# --------------------------------------------------

target_names = [
    id2label[i]
    for i in range(num_labels)
]

report = classification_report(
    true_labels,
    predictions,
    target_names=target_names,
    zero_division=0
)

print("\n" + "=" * 60)
print("PER-LABEL CLASSIFICATION REPORT")
print("=" * 60)

print(report)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

with open(
    OUTPUT_FOLDER / "classification_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(report)


metrics = {
    "threshold": threshold,
    "micro_precision": float(micro_precision),
    "micro_recall": float(micro_recall),
    "micro_f1": float(micro_f1),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "exact_match": float(exact_match)
}

with open(
    OUTPUT_FOLDER / "metrics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=2
    )


print("\nEvaluation completed successfully!")

print("\nResults saved to:")

print(
    OUTPUT_FOLDER / "metrics.json"
)

print(
    OUTPUT_FOLDER / "classification_report.txt"
)