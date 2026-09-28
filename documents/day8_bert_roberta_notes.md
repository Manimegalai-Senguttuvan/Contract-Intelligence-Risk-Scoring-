# Day 8 - BERT and RoBERTa Notes

## Objective

Understand BERT and RoBERTa and their use in our legal contract NLP project.

## BERT

BERT is a Transformer-based NLP model that understands the context of words by looking at both the previous and following words in a sentence. It can be fine-tuned for tasks such as entity recognition and text classification.

## RoBERTa

RoBERTa is an improved version of BERT with optimized training methods. It can also be fine-tuned for specific NLP tasks.

## Use in Our Project

We can fine-tune BERT or RoBERTa on the CUAD legal contract dataset to identify and classify complex legal clauses. This can provide better contextual understanding than our spaCy baseline.

## spaCy vs BERT/RoBERTa

* spaCy → Basic baseline NER
* BERT/RoBERTa → Context-aware NLP and complex clause classification
* spaCy → Faster and simpler
* BERT/RoBERTa → More computationally demanding but suitable for fine-tuning

## Conclusion

BERT/RoBERTa will be used in the advanced NLP stage of our project. The spaCy results from Days 6 and 7 will serve as our baseline for comparison.
