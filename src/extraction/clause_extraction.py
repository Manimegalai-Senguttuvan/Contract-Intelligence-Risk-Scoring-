"""
Clause extraction module for Zaalima Contract Intelligence.
Provides CUAD clause segmentation and classification using Legal-RoBERTa and semantic patterns.
"""
from typing import List, Dict, Any
from src.risk_scoring.risk_score import (
    classify_clauses,
    segment_into_clauses,
    load_model_and_tokenizer,
    CUAD_KEYWORDS
)

__all__ = [
    "classify_clauses",
    "segment_into_clauses",
    "load_model_and_tokenizer",
    "CUAD_KEYWORDS"
]


def extract_clauses_from_text(text: str) -> List[Dict[str, Any]]:
    """Convenience helper to extract and classify clauses from contract text."""
    return classify_clauses(text)
