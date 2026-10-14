import os
import re
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np


# --------------------------------------------------
# CONFIGURATION & PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_DIR = PROJECT_ROOT / "models" / "legal_roberta_clause_classifier"
LABELS_FILE = PROJECT_ROOT / "dataset" / "processed" / "labels.json"


# --------------------------------------------------
# CUAD CLAUSE DEFINITIONS & RISK WEIGHTS
# --------------------------------------------------

CLAUSE_RISK_MAP = {
    "Uncapped Liability": {
        "severity": "HIGH",
        "weight": 25,
        "category": "Liability",
        "description": "Exposes the organization to unlimited financial liability without a defined cap or ceiling.",
        "recommendation": "Negotiate a monetary liability cap tied to fees paid under the contract (e.g. 12 months fees)."
    },
    "Liquidated Damages": {
        "severity": "HIGH",
        "weight": 18,
        "category": "Financial",
        "description": "Pre-determined damages may require paying significant penalties regardless of actual damages.",
        "recommendation": "Cap liquidated damages or replace with actual quantifiable damages proven in court."
    },
    "Non-Compete": {
        "severity": "HIGH",
        "weight": 18,
        "category": "Restrictive Covenant",
        "description": "Restricts future commercial activities, market entry, or competing services.",
        "recommendation": "Narrow geographic scope, duration (e.g., maximum 6-12 months), and specific market lines."
    },
    "Covenant Not To Sue": {
        "severity": "HIGH",
        "weight": 15,
        "category": "Dispute Resolution",
        "description": "Waives right to initiate legal claims or dispute proceedings.",
        "recommendation": "Ensure mutual waiver or carve out claims for gross negligence, willful misconduct, and breach."
    },
    "Exclusivity": {
        "severity": "MEDIUM",
        "weight": 12,
        "category": "Commercial",
        "description": "Exclusivity covenants prevent engaging alternative vendors or customers in the defined domain.",
        "recommendation": "Define strict performance milestones required to maintain exclusivity."
    },
    "Ip Ownership Assignment": {
        "severity": "MEDIUM",
        "weight": 12,
        "category": "Intellectual Property",
        "description": "Transfers title and ownership of newly developed or existing intellectual property.",
        "recommendation": "Confirm background IP is retained and only custom deliverables are assigned upon full payment."
    },
    "Joint Ip Ownership": {
        "severity": "MEDIUM",
        "weight": 10,
        "category": "Intellectual Property",
        "description": "Joint ownership often creates complications regarding licensing and enforcement rights.",
        "recommendation": "Specify which party has primary operational and commercial licensing rights."
    },
    "No-Solicit Of Customers": {
        "severity": "MEDIUM",
        "weight": 10,
        "category": "Restrictive Covenant",
        "description": "Restricts reaching out to or doing business with customers of the counterparty.",
        "recommendation": "Ensure restriction applies solely to active accounts introduced during the contract term."
    },
    "No-Solicit Of Employees": {
        "severity": "MEDIUM",
        "weight": 8,
        "category": "Restrictive Covenant",
        "description": "Prohibits hiring or soliciting employees of the other party.",
        "recommendation": "Permit general public solicitations and job advertisements."
    },
    "Price Restrictions": {
        "severity": "MEDIUM",
        "weight": 10,
        "category": "Pricing",
        "description": "Restricts price adjustments or imposes price freezes despite inflation or cost increases.",
        "recommendation": "Incorporate annual indexation or CPI adjustment clauses."
    },
    "Minimum Commitment": {
        "severity": "MEDIUM",
        "weight": 10,
        "category": "Financial",
        "description": "Mandatory minimum order or spend quotas required regardless of actual need.",
        "recommendation": "Negotiate quarterly true-ups or lower minimum thresholds with rollover credits."
    },
    "Most Favored Nation": {
        "severity": "MEDIUM",
        "weight": 10,
        "category": "Commercial",
        "description": "Requires matching the lowest pricing or most favorable terms given to any other customer.",
        "recommendation": "Limit to similarly situated customers with equivalent volumes."
    },
    "Termination For Convenience": {
        "severity": "MEDIUM",
        "weight": 8,
        "category": "Termination",
        "description": "Counterparty can exit the contract at will without showing cause or breach.",
        "recommendation": "Require adequate advance notice (e.g., 60-90 days) and reimbursement of unamortized investments."
    },
    "Change Of Control": {
        "severity": "MEDIUM",
        "weight": 8,
        "category": "Governance",
        "description": "M&A, restructuring, or ownership changes trigger termination rights.",
        "recommendation": "Exclude internal corporate reorganizations and standard venture financing."
    },
    "Cap On Liability": {
        "severity": "LOW",
        "weight": -5,  # Having a liability cap reduces contract risk!
        "category": "Liability",
        "description": "Contract includes a defined ceiling limiting total recoverable damages.",
        "recommendation": "Verify the cap amount is proportional to the total contract value."
    },
    "Governing Law": {
        "severity": "LOW",
        "weight": -5,
        "category": "Governance",
        "description": "Clear choice of law and jurisdiction specified.",
        "recommendation": "Ensure local courts or familiar neutral jurisdictions are designated."
    },
    "Audit Rights": {
        "severity": "LOW",
        "weight": 5,
        "category": "Compliance",
        "description": "Allows inspection of books, records, and facilities.",
        "recommendation": "Limit audit frequency to once annually with at least 15 business days prior written notice."
    },
    "Warranty Duration": {
        "severity": "LOW",
        "weight": 5,
        "category": "Warranty",
        "description": "Defines warranty coverage duration for deliverables or services.",
        "recommendation": "Ensure warranty remedies are clearly specified (repair, replace, or refund)."
    }
}


# --------------------------------------------------
# MODEL & TOKENIZER LAZY LOADER
# --------------------------------------------------

_model = None
_tokenizer = None
_labels_cache = None


def get_labels():
    """Load label mappings from labels.json or fallback."""
    global _labels_cache
    if _labels_cache is not None:
        return _labels_cache

    if LABELS_FILE.exists():
        with open(LABELS_FILE, "r", encoding="utf-8") as f:
            _labels_cache = json.load(f)
    elif (MODEL_DIR / "config.json").exists():
        with open(MODEL_DIR / "config.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)
            _labels_cache = {
                "id2label": cfg.get("id2label", {}),
                "label2id": cfg.get("label2id", {}),
                "num_labels": len(cfg.get("id2label", {}))
            }
    else:
        # Fallback default 41 CUAD labels
        _labels_cache = {
            "id2label": {str(i): k for i, k in enumerate(CLAUSE_RISK_MAP.keys())},
            "label2id": {k: i for i, k in enumerate(CLAUSE_RISK_MAP.keys())},
            "num_labels": len(CLAUSE_RISK_MAP)
        }
    return _labels_cache


def load_model_and_tokenizer():
    """Lazy load Legal-RoBERTa model and tokenizer."""
    global _model, _tokenizer
    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer_path = PROJECT_ROOT / "dataset" / "tokenized" / "tokenizer"
    if tokenizer_path.exists():
        _tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    else:
        _tokenizer = AutoTokenizer.from_pretrained("saibo/legal-roberta-base")

    if MODEL_DIR.exists():
        _model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
        _model.eval()
        if torch.cuda.is_available():
            _model.to("cuda")
    else:
        _model = None

    return _model, _tokenizer


# --------------------------------------------------
# CLAUSE CLASSIFICATION ENGINE
# --------------------------------------------------

# Rule-based heuristics for CUAD clauses for instant and robust fallback
CUAD_KEYWORDS = {
    "Uncapped Liability": [r"without limitation of liability", r"liability shall be unlimited", r"uncapped liability", r"no aggregate limit of liability"],
    "Cap On Liability": [r"limitation of liability", r"aggregate liability shall not exceed", r"maximum liability", r"capped at", r"liability under this agreement shall be limited"],
    "Liquidated Damages": [r"liquidated damages", r"pre-agreed damages", r"penalty for late", r"specified amount as damages"],
    "Non-Compete": [r"shall not compete", r"non-competition", r"covenant not to compete", r"refrain from engaging in any business that competes"],
    "Covenant Not To Sue": [r"covenant not to sue", r"waives any right to sue", r"agrees not to bring any action"],
    "Exclusivity": [r"exclusive basis", r"exclusive rights", r"sole and exclusive", r"exclusivity"],
    "No-Solicit Of Customers": [r"not solicit any customer", r"non-solicitation of clients", r"refrain from soliciting customers"],
    "No-Solicit Of Employees": [r"not solicit any employee", r"non-solicitation of personnel", r"refrain from recruiting or soliciting"],
    "Ip Ownership Assignment": [r"assigns all right, title and interest", r"work made for hire", r"sole property of client", r"all intellectual property shall belong to"],
    "Joint Ip Ownership": [r"jointly owned", r"joint ownership of intellectual property", r"tenants in common with respect to ip"],
    "Audit Rights": [r"audit", r"inspection of books and records", r"right to examine", r"inspect the premises"],
    "Termination For Convenience": [r"terminate for convenience", r"terminate without cause", r"terminate this agreement at any time for any reason"],
    "Governing Law": [r"governed by the laws of", r"laws of the state of", r"jurisdiction of the courts"],
    "Notice Period To Terminate Renewal": [r"notice of non-renewal", r"written notice prior to expiration of the initial term", r"automatic renewal unless notified"],
    "Renewal Term": [r"automatically renew", r"renewal term", r"extended for successive periods"],
    "Warranty Duration": [r"warrants for a period of", r"warranty period of", r"express warranties shall survive for"],
    "Price Restrictions": [r"fixed pricing", r"price freeze", r"prices shall not increase", r"most favored customer pricing"],
    "Minimum Commitment": [r"minimum purchase commitment", r"minimum order value", r"guaranteed minimum spend"],
    "Most Favored Nation": [r"most favored nation", r"most-favored customer", r"prices no less favorable than"],
    "Change Of Control": [r"change of control", r"merger, acquisition, or sale of substantially all"],
    "Affiliate License-Licensee": [r"affiliate license", r"license includes affiliates", r"affiliates of licensee"],
    "Parties": [r"by and between", r"agreement is entered into between", r"parties hereto"],
    "Document Name": [r"agreement", r"contract", r"memorandum of understanding", r"non-disclosure agreement"],
    "Effective Date": [r"effective date", r"dated as of", r"commencing on"],
    "Expiration Date": [r"expiration date", r"valid until", r"shall expire on"]
}


def segment_into_clauses(text: str) -> List[str]:
    """Break contract text into logical paragraphs or clause chunks."""
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if len(p.strip()) > 30]
    if len(paragraphs) <= 1:
        # Fallback to sentence splitting
        paragraphs = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 40]
    return paragraphs


def classify_clauses(text: str, confidence_threshold: float = 0.5) -> List[Dict[str, Any]]:
    """
    Detect and classify clauses in the contract text.
    Combines trained Legal-RoBERTa model predictions with CUAD pattern recognizers.
    """
    detected_clauses: List[Dict[str, Any]] = []
    seen_types = set()

    # Rule-based / semantic pattern detection
    for clause_type, patterns in CUAD_KEYWORDS.items():
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                # Find the surrounding sentence / snippet
                start = max(0, match.start() - 60)
                end = min(len(text), match.end() + 100)
                snippet = text[start:end].strip()
                if not snippet.startswith("..."):
                    snippet = "..." + snippet
                if not snippet.endswith("..."):
                    snippet = snippet + "..."

                if clause_type not in seen_types:
                    seen_types.add(clause_type)
                    risk_meta = CLAUSE_RISK_MAP.get(clause_type, {
                        "severity": "LOW",
                        "weight": 0,
                        "category": "General",
                        "description": f"Standard {clause_type} detected.",
                        "recommendation": "Review clause for commercial alignment."
                    })
                    detected_clauses.append({
                        "clause_type": clause_type,
                        "confidence": 0.88,
                        "snippet": snippet,
                        "severity": risk_meta["severity"],
                        "category": risk_meta["category"],
                        "source": "CUAD Pattern Engine"
                    })
                break

    # Optional Legal-RoBERTa transformer inference
    try:
        model, tokenizer = load_model_and_tokenizer()
        if model is not None and tokenizer is not None:
            import torch
            chunks = segment_into_clauses(text)[:10]  # Score first 10 significant clauses
            labels_info = get_labels()
            id2label = labels_info["id2label"]

            for chunk in chunks:
                inputs = tokenizer(
                    chunk,
                    max_length=256,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt"
                )
                device = "cuda" if torch.cuda.is_available() else "cpu"
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.no_grad():
                    outputs = model(**inputs)
                    logits = outputs.logits.detach().cpu().numpy()[0]
                    probs = 1 / (1 + np.exp(-logits))

                # Extract classes above threshold
                for idx, prob in enumerate(probs):
                    if prob >= confidence_threshold:
                        lbl_name = id2label.get(str(idx), id2label.get(idx, f"Label-{idx}"))
                        if lbl_name not in seen_types:
                            seen_types.add(lbl_name)
                            risk_meta = CLAUSE_RISK_MAP.get(lbl_name, {
                                "severity": "LOW",
                                "weight": 0,
                                "category": "General",
                                "description": f"Detected {lbl_name} clause.",
                                "recommendation": "Review clause provisions."
                            })
                            detected_clauses.append({
                                "clause_type": lbl_name,
                                "confidence": round(float(prob), 3),
                                "snippet": chunk[:160] + "...",
                                "severity": risk_meta["severity"],
                                "category": risk_meta["category"],
                                "source": "Legal-RoBERTa"
                            })
    except Exception as e:
        # Fallback to rule-based detection without interruption
        pass

    return detected_clauses


# --------------------------------------------------
# RISK SCORING ENGINE
# --------------------------------------------------

def calculate_risk_score(
    contract_info: Dict[str, Any],
    detected_clauses: List[Dict[str, Any]],
    raw_text: str = ""
) -> Dict[str, Any]:
    """
    Computes an overall legal risk score (0-100), identifies risk factors,
    evaluates metadata deficiencies, and provides actionable recommendations.
    """
    base_score = 20
    risk_score = base_score
    risk_factors: List[Dict[str, Any]] = []
    positive_factors: List[str] = []

    detected_clause_types = {c["clause_type"] for c in detected_clauses}

    # 1. Clause-Based Risks
    for clause_type, meta in CLAUSE_RISK_MAP.items():
        if clause_type in detected_clause_types:
            weight = meta["weight"]
            if weight > 0:
                risk_score += weight
                risk_factors.append({
                    "id": f"risk_{clause_type.lower().replace(' ', '_')}",
                    "title": f"{clause_type} Identified",
                    "severity": meta["severity"],
                    "category": meta["category"],
                    "impact": f"+{weight} risk points",
                    "description": meta["description"],
                    "recommendation": meta["recommendation"]
                })
            elif weight < 0:
                risk_score += weight  # reduces risk
                positive_factors.append(f"{clause_type} present ({meta['description']})")

    # 2. Metadata-Based Risks

    # Notice Period Risk
    notice = contract_info.get("notice_period")
    if notice:
        num_match = re.search(r'\d+', str(notice))
        if num_match:
            days = int(num_match.group())
            if days < 15:
                risk_score += 15
                risk_factors.append({
                    "id": "risk_short_notice",
                    "title": f"Short Notice Period ({days} days)",
                    "severity": "HIGH",
                    "category": "Termination",
                    "impact": "+15 risk points",
                    "description": f"Notice period of {days} days is critically short to transition services or dispute termination.",
                    "recommendation": "Negotiate a standard notice window of at least 30 to 60 days."
                })
            elif days >= 30:
                risk_score -= 5
                positive_factors.append(f"Standard {days}-day notice period provides adequate transition time.")
    else:
        risk_score += 10
        risk_factors.append({
            "id": "risk_missing_notice",
            "title": "Undefined Notice Period",
            "severity": "MEDIUM",
            "category": "Termination",
            "impact": "+10 risk points",
            "description": "Notice period for termination or non-renewal is not explicitly stated.",
            "recommendation": "Insert explicit 30 or 60 days written notice requirement."
        })

    # Parties Missing
    if not contract_info.get("party_1") or not contract_info.get("party_2"):
        risk_score += 15
        risk_factors.append({
            "id": "risk_unidentified_parties",
            "title": "Ambiguous Contract Parties",
            "severity": "HIGH",
            "category": "Enforceability",
            "impact": "+15 risk points",
            "description": "Both contracting entities were not clearly identified in the preamble.",
            "recommendation": "Clearly state legal corporate names, state of incorporation, and registered addresses."
        })
    else:
        positive_factors.append(f"Clear counterparties: {contract_info.get('party_1')} and {contract_info.get('party_2')}.")

    # Governing Law / Jurisdiction Missing
    if not contract_info.get("jurisdiction"):
        risk_score += 10
        risk_factors.append({
            "id": "risk_missing_jurisdiction",
            "title": "Missing Governing Law",
            "severity": "MEDIUM",
            "category": "Governance",
            "impact": "+10 risk points",
            "description": "Absence of governing law clause causes jurisdictional uncertainty during disputes.",
            "recommendation": "Add a standard governing law and venue clause designating local or neutral courts."
        })
    else:
        positive_factors.append(f"Governed under laws of {contract_info.get('jurisdiction')}.")

    # Expiration Date / Term Missing
    if not contract_info.get("ending_date") and not contract_info.get("contract_duration"):
        risk_score += 10
        risk_factors.append({
            "id": "risk_indefinite_term",
            "title": "Indefinite Contract Term",
            "severity": "MEDIUM",
            "category": "Duration",
            "impact": "+10 risk points",
            "description": "No explicit expiration date or fixed duration found. Contract may be perpetual.",
            "recommendation": "Establish a clear end date or initial term (e.g. 1-3 years) with explicit renewal conditions."
        })

    # Clamp Risk Score between 0 and 100
    risk_score = max(5, min(95, risk_score))

    # Determine Risk Level
    if risk_score <= 35:
        risk_level = "Low"
        risk_summary = "Contract contains standard, balanced terms with minimal exposure."
    elif risk_score <= 68:
        risk_level = "Medium"
        risk_summary = "Moderate risks identified in termination, liability, or restrictive clauses. Legal review recommended."
    else:
        risk_level = "High"
        risk_summary = "High-risk terms detected (e.g., uncapped liability, severe non-competes, or short notice). Negotiation strongly advised."

    # Sort risk factors by severity: HIGH first, then MEDIUM, then LOW
    severity_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    risk_factors.sort(key=lambda x: severity_order.get(x["severity"], 3))

    return {
        "risk_score": int(risk_score),
        "risk_level": risk_level,
        "risk_summary": risk_summary,
        "risk_factors_count": len(risk_factors),
        "risk_factors": risk_factors,
        "positive_factors": positive_factors
    }


# --------------------------------------------------
# COMPREHENSIVE CONTRACT INTELLIGENCE PIPELINE
# --------------------------------------------------

def analyze_contract_intelligence(text: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    End-to-end intelligence function:
    1. Extracts contract metadata & SpaCy NER entities.
    2. Detects CUAD clauses using Legal-RoBERTa and semantic patterns.
    3. Evaluates comprehensive legal risk score and risk factors.
    """
    from src.extraction.ner import extract_contract_information

    ner_results = extract_contract_information(text)
    contract_info = ner_results["contract_information"]
    entities = ner_results["entities"]

    detected_clauses = classify_clauses(text)
    risk_analysis = calculate_risk_score(contract_info, detected_clauses, raw_text=text)

    return {
        "contract_information": contract_info,
        "entities": entities,
        "clauses": detected_clauses,
        "risk_analysis": risk_analysis,
        "metadata": metadata or {}
    }


if __name__ == "__main__":
    sample_text = (
        "This Agreement is entered into on January 15, 2026, by and between "
        "ABC Technologies Pvt Ltd (\"Client\") and XYZ Solutions Ltd (\"Provider\"). "
        "Provider agrees to provide cloud infrastructure services to Client. "
        "The contract value is $50,000 and valid until December 31, 2027. "
        "Either party may terminate this agreement for convenience by providing thirty days written notice. "
        "In no event shall either party's aggregate liability under this agreement exceed the total fees paid. "
        "This agreement shall be governed by the laws of California."
    )

    results = analyze_contract_intelligence(sample_text)
    print("\n==========================================")
    print("      CONTRACT INTELLIGENCE & RISK")
    print("==========================================")
    print(f"Risk Score : {results['risk_analysis']['risk_score']}/100 ({results['risk_analysis']['risk_level']})")
    print(f"Summary    : {results['risk_analysis']['risk_summary']}")
    print(f"Clauses    : {len(results['clauses'])} detected")
    print(f"Risk Flags : {len(results['risk_analysis']['risk_factors'])}")
    for f in results['risk_analysis']['risk_factors']:
        print(f" - [{f['severity']}] {f['title']}: {f['description']}")
