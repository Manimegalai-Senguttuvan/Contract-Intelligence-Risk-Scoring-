# Week 2 – Transformer Fine-Tuning Setup

## Objective

The next stage of the project is to fine-tune a Transformer-based NLP model
for legal clause classification using the CUAD dataset.

## Planned Model

The implementation will use a pretrained Transformer model such as
RoBERTa/BERT and fine-tune it on the CUAD clause classification dataset.

## Dataset

The Week 1 preprocessing pipeline prepares the CUAD data into:

- train.json
- validation.json
- test.json
- labels.json

The processed dataset will be used for Transformer training and evaluation.

## Implementation Plan

1. Load the processed CUAD dataset.
2. Load the pretrained Transformer tokenizer.
3. Tokenize clause text.
4. Map clause labels to numerical IDs.
5. Prepare the training and validation datasets.
6. Fine-tune the Transformer model.
7. Evaluate using Precision, Recall and F1-score.

## Current Status

Transformer fine-tuning setup is being prepared.
The processed CUAD dataset from the Week 1 preprocessing pipeline will be
used for the implementation.