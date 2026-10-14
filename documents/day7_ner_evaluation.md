  # Day 7 - Baseline NER Evaluation

## Objective

Evaluate the performance of the spaCy baseline NER model on a sample legal contract.

## Evaluation Results

| Metric             | Result |
| ------------------ | -----: |
| Expected Entities  |      7 |
| Detected Entities  |      9 |
| Correct Entities   |      6 |
| Missed Entities    |      1 |
| Incorrect Entities |      3 |
| Precision          |   0.67 |
| Recall             |   0.86 |
| F1-Score           |   0.75 |

## Correctly Detected Entities

* ABC Technologies Pvt Ltd → ORG
* XYZ Solutions Ltd. → ORG
* January 15, 2026 → DATE
* December 31, 2027 → DATE
* Hyderabad → GPE
* India → GPE

## Missed Entity

* $50,000 → MONEY

## Incorrect Entities

* 50,000 → MONEY
* Agreement → PRODUCT
* thirty days → DATE

## Observations

The baseline spaCy model successfully identifies the main organizations, dates, and geographic entities in the sample legal contract.

The monetary value was detected as `50,000` instead of `$50,000`. This is mainly an entity span or boundary mismatch.

The model also produced some false positives such as `Agreement` and `thirty days`.

The baseline achieved:

* Precision: 0.67
* Recall: 0.86
* F1-Score: 0.75

These results provide a baseline for future improvement using legal-domain transformer models and post-processing techniques.

## Conclusion

The baseline NER system is functional and can identify several important entities in a legal contract. However, legal contracts contain domain-specific terminology and context that a generic spaCy model may not fully understand.

Future stages will improve entity and legal clause recognition using domain-specific transformer models and additional rules.
