import spacy
from pathlib import Path

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "sample_contract.txt"

# Read contract
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    text = file.read()

# Run NER
doc = nlp(text)

# Expected entities from our sample contract
expected_entities = [
    ("ABC Technologies Pvt Ltd", "ORG"),
    ("XYZ Solutions Ltd.", "ORG"),
    ("January 15, 2026", "DATE"),
    ("$50,000", "MONEY"),
    ("Hyderabad", "GPE"),
    ("India", "GPE"),
    ("December 31, 2027", "DATE"),
]

# Detected entities
detected_entities = [
    (entity.text, entity.label_)
    for entity in doc.ents
]

# Convert to sets for comparison
expected_set = set(expected_entities)
detected_set = set(detected_entities)

# Calculate correct, missed and incorrect entities
correct = expected_set.intersection(detected_set)
missed = expected_set - detected_set
incorrect = detected_set - expected_set

# Calculate precision, recall and F1-score
if len(detected_set) > 0:
    precision = len(correct) / len(detected_set)
else:
    precision = 0

if len(expected_set) > 0:
    recall = len(correct) / len(expected_set)
else:
    recall = 0

if precision + recall > 0:
    f1_score = 2 * precision * recall / (precision + recall)
else:
    f1_score = 0

# Display results
print("\n==========================================")
print("        DAY 7 - NER EVALUATION")
print("==========================================\n")

print("Expected Entities :", len(expected_set))
print("Detected Entities :", len(detected_set))
print("Correct Entities  :", len(correct))
print("Missed Entities   :", len(missed))
print("Incorrect Entities:", len(incorrect))

print("\n------------------------------------------")
print("Correct Entities")
print("------------------------------------------")

for entity in sorted(correct):
    print(entity[0], "->", entity[1])

print("\n------------------------------------------")
print("Missed Entities")
print("------------------------------------------")

for entity in sorted(missed):
    print(entity[0], "->", entity[1])

print("\n------------------------------------------")
print("Incorrect Entities")
print("------------------------------------------")

for entity in sorted(incorrect):
    print(entity[0], "->", entity[1])

print("\n------------------------------------------")
print("Evaluation Metrics")
print("------------------------------------------")

print(f"Precision : {precision:.2f}")
print(f"Recall    : {recall:.2f}")
print(f"F1-Score  : {f1_score:.2f}")

print("\n==========================================")