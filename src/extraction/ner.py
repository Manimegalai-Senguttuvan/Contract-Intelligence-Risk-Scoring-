import re
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional

import spacy


# --------------------------------------------------
# SPACY MODEL LOADER (LAZY / CACHED)
# --------------------------------------------------

_nlp_instance = None


def get_nlp():
    """Load or return cached spaCy NLP model."""
    global _nlp_instance
    if _nlp_instance is None:
        try:
            _nlp_instance = spacy.load("en_core_web_sm")
        except OSError:
            # If not installed as package, try downloading or fallback
            from spacy.cli import download
            download("en_core_web_sm")
            _nlp_instance = spacy.load("en_core_web_sm")
    return _nlp_instance


# --------------------------------------------------
# NUMBER WORDS MAPPER
# --------------------------------------------------

NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40",
    "fifty": "50", "sixty": "60", "ninety": "90"
}


# --------------------------------------------------
# PARSING HELPERS
# --------------------------------------------------

def parse_date_string(date_str: str) -> Optional[datetime]:
    """Try to parse various date formats into datetime object."""
    if not date_str:
        return None
    cleaned = re.sub(r'(\d+)(st|nd|rd|th)', r'\1', date_str.strip())
    formats = [
        "%B %d, %Y",
        "%B %d %Y",
        "%b %d, %Y",
        "%d %B %Y",
        "%d %b %Y",
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%d/%m/%Y"
    ]
    for fmt in formats:
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


# --------------------------------------------------
# EXTRACT CONTRACT INFORMATION
# --------------------------------------------------

def extract_contract_information(text: str) -> Dict[str, Any]:
    """
    Extracts named entities and structured contract intelligence fields from text.
    Maintains full backward compatibility with the original schema while adding
    robust pattern matching and entity recognition.
    """
    nlp = get_nlp()
    doc = nlp(text)

    # 1. SpaCy NER Entities
    entities: List[Dict[str, Any]] = []
    for entity in doc.ents:
        entities.append({
            "text": entity.text,
            "label": entity.label_,
            "start": entity.start_char,
            "end": entity.end_char
        })

    contract_info: Dict[str, Any] = {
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
    # 2. FIND PARTIES / ORGANIZATIONS
    # --------------------------------------------------
    # Primary: Extract distinct organizations / persons via SpaCy
    candidate_orgs = []
    ignored_entities = {"agreement", "contract", "parties", "party", "client", "provider", "vendor", "customer", "contractor"}
    for ent in doc.ents:
        if ent.label_ in ["ORG", "PERSON"]:
            clean_name = ent.text.strip(" ,.\n\t\"'")
            if len(clean_name) > 2 and clean_name not in candidate_orgs and "\n" not in clean_name:
                if clean_name.lower() not in ignored_entities:
                    candidate_orgs.append(clean_name)

    if len(candidate_orgs) >= 1:
        contract_info["party_1"] = candidate_orgs[0]
    if len(candidate_orgs) >= 2:
        contract_info["party_2"] = candidate_orgs[1]

    # Fallback to preamble regex if either party is still missing
    if not contract_info["party_1"] or not contract_info["party_2"]:
        between_match = re.search(
            r"(?:by and between|between)\s+"
            r"([A-Z0-9][A-Za-z0-9\s,\.\-–—]+?)\s*(?:\([^\)]+\)|,\s*(?:a|an)\s+[A-Za-z\s]+)?\s+"
            r"and\s+([A-Z0-9][A-Za-z0-9\s,\.\-–—]+?)(?:\s*\([^\)]+\)|\s*,|\s*\.|\s+dated|\s+collectively)",
            text,
            re.IGNORECASE
        )
        if between_match:
            p1 = re.sub(r'\s+', ' ', between_match.group(1)).strip(" ,.\n\t\"'")
            p2 = re.sub(r'\s+', ' ', between_match.group(2)).strip(" ,.\n\t\"'")
            if not contract_info["party_1"] and len(p1) > 2:
                contract_info["party_1"] = p1
            if not contract_info["party_2"] and len(p2) > 2:
                contract_info["party_2"] = p2

    # --------------------------------------------------
    # 3. FIND STARTING / EFFECTIVE DATE
    # --------------------------------------------------
    start_patterns = [
        r"(effective from|effective on|starts on|starting from|effective date is|as of)\s+([A-Z][a-z]+\s+\d{1,2}(?:st|nd|rd|th)?,\s+\d{4})",
        r"(effective as of|dated as of|made as of|commencing on)\s+([A-Z][a-z]+\s+\d{1,2}(?:st|nd|rd|th)?,\s+\d{4})",
        r"(effective date|commencement date)[\s:]+([A-Z][a-z]+\s+\d{1,2}(?:st|nd|rd|th)?,\s+\d{4})",
        r"(effective from|effective on|effective date)[\s:]+(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})"
    ]
    for pattern in start_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            contract_info["starting_date"] = match.group(2)
            break

    # If still not found, check SpaCy DATE entities in the first 1000 characters
    if not contract_info["starting_date"]:
        for ent in doc.ents:
            if ent.label_ == "DATE" and ent.start_char < 1200:
                dt = parse_date_string(ent.text)
                if dt:
                    contract_info["starting_date"] = dt.strftime("%B %d, %Y")
                    break

    # --------------------------------------------------
    # 4. FIND ENDING / EXPIRATION DATE
    # --------------------------------------------------
    end_patterns = [
        r"(valid until|expires on|ending on|ends on|expiration date is)\s+([A-Z][a-z]+\s+\d{1,2}(?:st|nd|rd|th)?,\s+\d{4})",
        r"(terminate on|shall expire on|conclusion date)[\s:]+([A-Z][a-z]+\s+\d{1,2}(?:st|nd|rd|th)?,\s+\d{4})",
        r"(valid until|expires on|expiration date)[\s:]+(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})"
    ]
    for pattern in end_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            contract_info["ending_date"] = match.group(2)
            break

    # --------------------------------------------------
    # 5. FIND CONTRACT VALUE
    # --------------------------------------------------
    money_patterns = [
        r"contract\s+value\s+is\s+(\$\s?[\d,]+(?:\.\d+)?)",
        r"(?:fee|compensation|total value|contract amount|sum of|consideration of)\s*(?:is|of|amounting to)?\s*(\$\s?[\d,]+(?:\.\d+)?|USD\s?[\d,]+|EUR\s?[\d,]+)",
        r"(\$\s?[\d,]+(?:\.\d+)?)\s*(?:per year|total|in aggregate)"
    ]
    for pattern in money_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            contract_info["contract_value"] = match.group(1).replace(" ", "")
            break

    # Check SpaCy MONEY entities as fallback
    if not contract_info["contract_value"]:
        for ent in doc.ents:
            if ent.label_ == "MONEY":
                contract_info["contract_value"] = ent.text.strip()
                break

    if not contract_info["contract_value"]:
        contract_info["contract_value"] = "Not found"

    # --------------------------------------------------
    # 6. FIND JURISDICTION / GOVERNING LAW
    # --------------------------------------------------
    jurisdiction_patterns = [
        r"governed by(?:, and construed in accordance with,)? the laws of\s+(?:the State of\s+)?([A-Za-z]+(?:,\s*[A-Za-z]+)?)",
        r"laws of\s+(?:the State of\s+)?([A-Za-z]+(?:,\s*[A-Za-z]+)?)\s+shall govern",
        r"jurisdiction of the courts of\s+([A-Za-z]+(?:,\s*[A-Za-z]+)?)"
    ]
    for pattern in jurisdiction_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            contract_info["jurisdiction"] = match.group(1).strip()
            break

    # --------------------------------------------------
    # 7. CALCULATE CONTRACT DURATION
    # --------------------------------------------------
    # First check explicit duration text like "for a period of 2 years", "initial term of 12 months"
    duration_match = re.search(
        r"(?:term of|period of|duration of)\s+(\d+|\w+)\s+(years?|months?|days?)",
        text,
        re.IGNORECASE
    )
    if duration_match:
        val = duration_match.group(1).lower()
        val_num = NUMBER_WORDS.get(val, val)
        unit = duration_match.group(2).lower()
        contract_info["contract_duration"] = f"{val_num} {unit}".capitalize()

    elif contract_info["starting_date"] and contract_info["ending_date"]:
        start_date = parse_date_string(contract_info["starting_date"])
        end_date = parse_date_string(contract_info["ending_date"])
        if start_date and end_date:
            years = end_date.year - start_date.year
            months = end_date.month - start_date.month
            if months < 0:
                years -= 1
                months += 12
            contract_info["contract_duration"] = f"Approximately {years} year {months} months"

    # --------------------------------------------------
    # 8. FIND TERMINATION CLAUSE
    # --------------------------------------------------
    for sentence in doc.sents:
        sentence_text = sentence.text.strip()
        if "terminate" in sentence_text.lower() and len(sentence_text) > 20:
            contract_info["termination"] = sentence_text
            break

    # --------------------------------------------------
    # 9. FIND NOTICE PERIOD
    # --------------------------------------------------
    notice_patterns = [
        r"(?:providing|giving|with|upon)\s+([A-Za-z]+|\d+)\s+days?(?:'|\s)\s*(?:prior)?\s*written\s+notice",
        r"notice\s+period\s+of\s+([A-Za-z]+|\d+)\s+days",
        r"written\s+notice\s+of\s+(?:at least\s+)?([A-Za-z]+|\d+)\s+days"
    ]
    for pattern in notice_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            val = match.group(1).lower()
            val_num = NUMBER_WORDS.get(val, val)
            contract_info["notice_period"] = f"{val_num} days"
            break

    # --------------------------------------------------
    # 10. FIND SERVICE DESCRIPTION
    # --------------------------------------------------
    service_patterns = [
        r"provide\s+(.+?)\s+services\s+to",
        r"scope of work includes\s+(.+?)(?:\.|\;|\n)",
        r"services to be performed:?\s*(.+?)(?:\.|\;|\n)"
    ]
    for pattern in service_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            service_name = match.group(1).strip()
            if not service_name.lower().endswith("services"):
                contract_info["service"] = f"{service_name} services"
            else:
                contract_info["service"] = service_name
            break

    return {
        "contract_information": contract_info,
        "entities": entities
    }


# --------------------------------------------------
# CLI ENTRY POINT (Preserved)
# --------------------------------------------------

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "sample_contract.txt"
    OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "ner_results.json"

    if INPUT_FILE.exists():
        with open(INPUT_FILE, "r", encoding="utf-8") as file:
            text = file.read()
    else:
        text = (
            "This Agreement is entered into on January 15, 2026, by and between "
            "ABC Technologies Pvt Ltd (\"Client\") and XYZ Solutions Ltd (\"Provider\"). "
            "Provider agrees to provide cloud infrastructure services to Client. "
            "The contract value is $50,000 and valid until December 31, 2027. "
            "Either party may terminate this agreement by providing thirty days written notice. "
            "This agreement shall be governed by the laws of California."
        )

    results = extract_contract_information(text)
    print("\n==========================================")
    print("          CONTRACT INTELLIGENCE (NER)")
    print("==========================================\n")
    for k, v in results["contract_information"].items():
        print(f"{k.replace('_', ' ').title():<20}: {v}")
    print(f"\nTotal Named Entities detected: {len(results['entities'])}")