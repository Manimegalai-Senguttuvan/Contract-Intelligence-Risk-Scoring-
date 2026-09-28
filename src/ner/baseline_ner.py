import spacy
import json
import re
from pathlib import Path
from datetime import datetime

# --------------------------------------------------
# LOAD SPACY MODEL
# --------------------------------------------------

nlp = spacy.load("en_core_web_sm")

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "sample_contract.txt"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "ner_results.json"

# --------------------------------------------------
# READ CONTRACT
# --------------------------------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    text = file.read()

# Process contract
doc = nlp(text)

# --------------------------------------------------
# GENERAL NER ENTITIES
# --------------------------------------------------

entities = []

for entity in doc.ents:
    entities.append({
        "text": entity.text,
        "label": entity.label_,
        "start": entity.start_char,
        "end": entity.end_char
    })

# --------------------------------------------------
# CONTRACT INFORMATION
# --------------------------------------------------

contract_info = {
    "party_1": None,
    "party_2": None,
    "starting_date": None,
    "ending_date": None,
    "contract_value": None,
    "jurisdiction": None,
    "contract_duration": None,
    "termination": None,
    "notice_period": None,
    "service": None
}

# --------------------------------------------------
# FIND PARTIES / ORGANIZATIONS
# --------------------------------------------------

organizations = []

for entity in doc.ents:
    if entity.label_ == "ORG":
        if entity.text not in organizations:
            organizations.append(entity.text)

if len(organizations) >= 1:
    contract_info["party_1"] = organizations[0]

if len(organizations) >= 2:
    contract_info["party_2"] = organizations[1]

# --------------------------------------------------
# FIND STARTING DATE
# --------------------------------------------------

start_pattern = r"(effective from|effective on|starts on|starting from)\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})"

start_match = re.search(
    start_pattern,
    text,
    re.IGNORECASE
)

if start_match:
    contract_info["starting_date"] = start_match.group(2)

# --------------------------------------------------
# FIND ENDING DATE
# --------------------------------------------------

end_pattern = r"(valid until|expires on|ending on|ends on)\s+([A-Z][a-z]+\s+\d{1,2},\s+\d{4})"

end_match = re.search(
    end_pattern,
    text,
    re.IGNORECASE
)

if end_match:
    contract_info["ending_date"] = end_match.group(2)

# --------------------------------------------------
# FIND CONTRACT VALUE
# --------------------------------------------------

# Extract contract value specifically after "contract value"
money_pattern = r"contract\s+value\s+is\s+(\$\s?[\d,]+(?:\.\d+)?)"
money_match = re.search(money_pattern, text, re.IGNORECASE)

if money_match:
    contract_info["contract_value"] = money_match.group(1)
else:
    contract_info["contract_value"] = "Not found"
    
# --------------------------------------------------
# FIND JURISDICTION
# --------------------------------------------------

jurisdiction_pattern = r"governed by the laws of\s+([A-Za-z]+(?:,\s*[A-Za-z]+)?)"

jurisdiction_match = re.search(
    jurisdiction_pattern,
    text,
    re.IGNORECASE
)

if jurisdiction_match:
    contract_info["jurisdiction"] = jurisdiction_match.group(1)

# --------------------------------------------------
# CALCULATE CONTRACT DURATION
# --------------------------------------------------

if contract_info["starting_date"] and contract_info["ending_date"]:

    start_date = datetime.strptime(
        contract_info["starting_date"],
        "%B %d, %Y"
    )

    end_date = datetime.strptime(
        contract_info["ending_date"],
        "%B %d, %Y"
    )

    years = end_date.year - start_date.year
    months = end_date.month - start_date.month

    if months < 0:
        years -= 1
        months += 12

    contract_info["contract_duration"] = (
        f"Approximately {years} year {months} months"
    )

# --------------------------------------------------
# FIND TERMINATION CLAUSE
# --------------------------------------------------

for sentence in doc.sents:

    sentence_text = sentence.text.strip()

    if "terminate" in sentence_text.lower():

        contract_info["termination"] = sentence_text

        break

# --------------------------------------------------
# FIND NOTICE PERIOD
# --------------------------------------------------

number_words = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "ninety": "90"
}

notice_pattern = r"(?:providing|giving|with)\s+([A-Za-z]+|\d+)\s+days?\s+written\s+notice"

notice_match = re.search(
    notice_pattern,
    text,
    re.IGNORECASE
)

if notice_match:

    notice_value = notice_match.group(1).lower()

    notice_number = number_words.get(
        notice_value,
        notice_value
    )

    contract_info["notice_period"] = (
        f"{notice_number} days"
    )

# --------------------------------------------------
# FIND SERVICE
# --------------------------------------------------

service_pattern = r"provide\s+(.+?)\s+services\s+to"

service_match = re.search(
    service_pattern,
    text,
    re.IGNORECASE
)

if service_match:

    service_name = service_match.group(1).strip()

    contract_info["service"] = (
        service_name + " services"
    )

# --------------------------------------------------
# DISPLAY CONTRACT INTELLIGENCE
# --------------------------------------------------

print("\n==========================================")
print("          CONTRACT INTELLIGENCE")
print("==========================================\n")

print("Party 1           :", contract_info["party_1"])
print("Party 2           :", contract_info["party_2"])
print("Starting Date     :", contract_info["starting_date"])
print("Ending Date       :", contract_info["ending_date"])
print("Contract Value    :", contract_info["contract_value"])
print("Jurisdiction      :", contract_info["jurisdiction"])
print("Contract Duration :", contract_info["contract_duration"])
print("Termination       :", contract_info["termination"])
print("Notice Period     :", contract_info["notice_period"])
print("Service           :", contract_info["service"])

# --------------------------------------------------
# DISPLAY RAW NER ENTITIES
# --------------------------------------------------

print("\n==========================================")
print("          DETECTED NER ENTITIES")
print("==========================================\n")

for entity in entities:

    print(f"Entity   : {entity['text']}")
    print(f"Type     : {entity['label']}")
    print(f"Position : {entity['start']} - {entity['end']}")
    print("-" * 40)

# --------------------------------------------------
# SAVE RESULTS TO JSON
# --------------------------------------------------

results = {
    "contract_information": contract_info,
    "entities": entities
}

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )

print("\nResults saved to:")
print(OUTPUT_FILE)