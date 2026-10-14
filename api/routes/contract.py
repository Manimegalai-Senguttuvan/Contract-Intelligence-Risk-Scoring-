import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import APIRouter, UploadFile, File, HTTPException, Body
from pydantic import BaseModel, Field

from src.extraction.ocr import extract_text_from_file, is_ocr_available
from src.extraction.ner import extract_contract_information
from src.risk_scoring.risk_score import (
    analyze_contract_intelligence,
    classify_clauses,
    calculate_risk_score
)

router = APIRouter(
    prefix="/contract",
    tags=["Contract Intelligence"]
)


# --------------------------------------------------
# PYDANTIC SCHEMAS FOR SWAGGER DOCUMENTATION
# --------------------------------------------------

class TextAnalysisRequest(BaseModel):
    text: str = Field(
        ...,
        description="Raw contract text or clause to analyze",
        example=(
            "This Agreement is entered into on January 15, 2026, by and between "
            "ABC Technologies Pvt Ltd (\"Client\") and XYZ Solutions Ltd (\"Provider\"). "
            "Provider agrees to provide cloud infrastructure services to Client. "
            "The contract value is $50,000 and valid until December 31, 2027. "
            "Either party may terminate this agreement for convenience by providing thirty days written notice. "
            "In no event shall either party's aggregate liability exceed total fees paid. "
            "This agreement shall be governed by the laws of California."
        )
    )


class RiskFactorItem(BaseModel):
    id: str
    title: str
    severity: str
    category: str
    impact: str
    description: str
    recommendation: str


class RiskAnalysisResponse(BaseModel):
    risk_score: int
    risk_level: str
    risk_summary: str
    risk_factors_count: int
    risk_factors: List[RiskFactorItem]
    positive_factors: List[str]


class ContractInfoModel(BaseModel):
    party_1: Optional[str]
    party_2: Optional[str]
    starting_date: Optional[str]
    ending_date: Optional[str]
    contract_value: Optional[str]
    jurisdiction: Optional[str]
    contract_duration: Optional[str]
    termination: Optional[str]
    notice_period: Optional[str]
    service: Optional[str]


class ClauseItem(BaseModel):
    clause_type: str
    confidence: float
    snippet: str
    severity: str
    category: str
    source: str


class EntityItem(BaseModel):
    text: str
    label: str
    start: int
    end: int


class FullAnalysisResponse(BaseModel):
    status: str
    filename: Optional[str] = None
    extraction_method: Optional[str] = None
    text_length: int
    contract_information: ContractInfoModel
    risk_analysis: RiskAnalysisResponse
    clauses: List[ClauseItem]
    entities: List[EntityItem]
    extracted_text_preview: str


# --------------------------------------------------
# SAMPLE CONTRACT
# --------------------------------------------------

SAMPLE_CONTRACT_TEXT = """MASTER SERVICES AGREEMENT

This Master Services Agreement (the "Agreement") is entered into and made effective as of January 15, 2026 (the "Effective Date"), by and between ABC Technologies Pvt Ltd, a technology company with offices in Bengaluru, India ("Client"), and XYZ Solutions Ltd, a Delaware corporation ("Provider").

1. SCOPE OF SERVICES
Provider agrees to provide enterprise cloud infrastructure management, cyber security monitoring, and DevOps deployment services to Client as described in applicable Statements of Work.

2. TERM AND DURATION
This Agreement shall commence on the Effective Date and shall remain valid until December 31, 2027 (the "Initial Term"), unless earlier terminated in accordance with the provisions herein.

3. FEES AND COMPENSATION
The total estimated contract value is $50,000 payable in monthly installments according to project milestones delivered.

4. TERMINATION AND NOTICE PERIOD
Either party may terminate this Agreement for convenience without cause by providing sixty (60) days prior written notice to the other party. Either party may terminate immediately upon material breach if such breach remains uncured for thirty (30) days following receipt of written notification.

5. LIMITATION OF LIABILITY
Except for breaches of confidentiality or gross negligence, in no event shall either party's aggregate liability arising out of or related to this Agreement exceed the total fees paid or payable by Client in the twelve (12) months preceding the claim.

6. RESTRICTIVE COVENANTS
During the term of this Agreement and for twelve (12) months thereafter, Provider agrees not to solicit for employment any employee of Client directly involved with the services provided hereunder.

7. GOVERNING LAW AND JURISDICTION
This Agreement shall be governed by and construed in accordance with the laws of California, without regard to conflict of law principles. The parties submit to the exclusive jurisdiction of the state and federal courts located in San Francisco, California.

IN WITNESS WHEREOF, the parties hereto have executed this Agreement as of the date first written above.
"""


@router.get(
    "/sample",
    summary="Get Sample Contract",
    description="Returns a realistic commercial agreement text for instant testing and demonstration."
)
async def get_sample_contract():
    return {
        "title": "Master Services Agreement (Sample)",
        "sample_text": SAMPLE_CONTRACT_TEXT,
        "format": "text/plain",
        "description": "Standard balanced commercial contract with parties, dates, liability cap, and notice period."
    }


# --------------------------------------------------
# ENDPOINT: ANALYZE TEXT (JSON)
# --------------------------------------------------

@router.post(
    "/analyze-text",
    response_model=FullAnalysisResponse,
    summary="Analyze Contract from Raw Text",
    description="Executes SpaCy NER, Legal-RoBERTa clause detection, and legal risk scoring on raw text."
)
async def analyze_text(payload: TextAnalysisRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Contract text cannot be empty.")

    analysis = analyze_contract_intelligence(text)

    preview = text[:500] + ("..." if len(text) > 500 else "")

    return {
        "status": "success",
        "filename": "raw_text_input.txt",
        "extraction_method": "Direct Text Input",
        "text_length": len(text),
        "contract_information": analysis["contract_information"],
        "risk_analysis": analysis["risk_analysis"],
        "clauses": analysis["clauses"],
        "entities": analysis["entities"],
        "extracted_text_preview": preview
    }


# --------------------------------------------------
# ENDPOINT: ANALYZE FILE (UPLOAD)
# --------------------------------------------------

@router.post(
    "/analyze",
    response_model=FullAnalysisResponse,
    summary="Analyze Uploaded Contract File",
    description="Upload a PDF, DOCX, TXT, or Image file. Automatically runs OCR, SpaCy NER, clause detection, and risk scoring."
)
async def analyze_file(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected.")

    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    allowed_extensions = [".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg", ".tiff"]

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed formats: PDF, DOCX, TXT, PNG, JPG, TIFF."
        )

    # Save uploaded file to a temporary file
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, filename)

    try:
        with open(temp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # 1. Extract text via OCR / Docx / Text reader
        extraction = extract_text_from_file(temp_path, original_filename=filename)
        text = extraction["text"]

        if not text.strip():
            raise HTTPException(
                status_code=422,
                detail="No text could be extracted from the uploaded document. For scanned PDFs, ensure Tesseract and Poppler are available."
            )

        # 2. Run end-to-end intelligence pipeline
        analysis = analyze_contract_intelligence(
            text,
            metadata={
                "filename": filename,
                "file_size": len(content),
                "extraction_method": extraction["method"]
            }
        )

        preview = text[:600] + ("..." if len(text) > 600 else "")

        return {
            "status": "success",
            "filename": filename,
            "extraction_method": extraction["method"],
            "text_length": len(text),
            "contract_information": analysis["contract_information"],
            "risk_analysis": analysis["risk_analysis"],
            "clauses": analysis["clauses"],
            "entities": analysis["entities"],
            "extracted_text_preview": preview
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# --------------------------------------------------
# STANDALONE EXTRACTION ENDPOINTS (OCR, NER, RISK)
# --------------------------------------------------

@router.post(
    "/ocr",
    tags=["Extraction"],
    summary="Standalone OCR Text Extraction",
    description="Upload a PDF or image file and receive the raw extracted text and page count."
)
async def standalone_ocr(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected.")

    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, file.filename)

    try:
        with open(temp_path, "wb") as f:
            content = await file.read()
            f.write(content)

        result = extract_text_from_file(temp_path, original_filename=file.filename)
        return {
            "status": "success",
            "filename": file.filename,
            "page_count": result.get("page_count", 1),
            "extraction_method": result.get("method"),
            "character_count": len(result["text"]),
            "extracted_text": result["text"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR failed: {str(e)}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@router.post(
    "/ner",
    tags=["Extraction"],
    summary="Standalone SpaCy NER Extraction",
    description="Extract named entities and contract metadata fields from contract text."
)
async def standalone_ner(payload: TextAnalysisRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    results = extract_contract_information(text)
    return {
        "status": "success",
        "contract_information": results["contract_information"],
        "entities_count": len(results["entities"]),
        "entities": results["entities"]
    }


@router.post(
    "/risk",
    summary="Standalone Legal Risk Assessment",
    description="Calculate risk score and identify risk factors from contract text."
)
async def standalone_risk(payload: TextAnalysisRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    ner_results = extract_contract_information(text)
    clauses = classify_clauses(text)
    risk = calculate_risk_score(ner_results["contract_information"], clauses, raw_text=text)

    return {
        "status": "success",
        "risk_analysis": risk,
        "detected_clauses_count": len(clauses),
        "detected_clauses": clauses
    }


# Backward compatibility for upload route
@router.post("/upload", summary="Legacy Upload Validation")
async def legacy_upload(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")

    allowed_extensions = [".pdf", ".docx", ".txt", ".png", ".jpg"]
    file_extension = os.path.splitext(file.filename)[1].lower()

    if file_extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Only {', '.join(allowed_extensions)} files are allowed"
        )

    return {
        "message": "File received successfully",
        "filename": file.filename,
        "content_type": file.content_type,
        "hint": "Use /contract/analyze to execute full OCR, NER, and risk scoring."
    }