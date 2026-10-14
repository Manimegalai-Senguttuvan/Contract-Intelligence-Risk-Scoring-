import os
import sys
from pathlib import Path
from typing import Dict, Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.routes.contract import router as contract_router
from src.extraction.ocr import is_ocr_available

FRONTEND_FILE = PROJECT_ROOT / "frontend" / "index.html"

tags_metadata = [
    {
        "name": "Contract Intelligence",
        "description": "End-to-end contract analysis: OCR, SpaCy NER, Legal-RoBERTa clause classification, and legal risk assessment."
    },
    {
        "name": "Extraction",
        "description": "Standalone OCR text extraction and SpaCy entity recognition endpoints."
    },
    {
        "name": "System",
        "description": "System health and status endpoints."
    }
]

app = FastAPI(
    title="Zaalima - Contract Intelligence API",
    description="""
# Zaalima Contract Intelligence API

An enterprise AI platform for automated contract analysis, clause classification, and legal risk scoring.

### Capabilities:
* **OCR Text Extraction**: Automated text extraction from scanned PDFs, Word documents (.docx), images (.png, .jpg), and text files via Tesseract OCR and Poppler.
* **Named Entity Recognition (NER)**: Powered by SpaCy (`en_core_web_sm`) to extract contracting parties, effective/expiration dates, jurisdiction, and financial amounts.
* **CUAD Clause Classification**: Powered by fine-tuned **Legal-RoBERTa** and CUAD semantic patterns to detect 41 standard commercial contract clauses.
* **Legal Risk Scoring**: Automated risk engine (0-100) evaluating high-liability risks, short notice periods, restrictive covenants, and missing terms with actionable mitigation recommendations.
""",
    version="1.0.0",
    openapi_tags=tags_metadata,
    docs_url="/docs",
    redoc_url="/redoc"
)

# --------------------------------------------------
# CORS MIDDLEWARE
# --------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include contract routes
app.include_router(contract_router)


# --------------------------------------------------
# ROOT & DASHBOARD ENDPOINTS
# --------------------------------------------------

@app.get("/", tags=["System"], summary="Web Dashboard or API status")
async def root(request: Request):
    """
    Returns the interactive Zaalima web frontend for browser requests,
    or JSON status if requesting application/json.
    """
    accept = request.headers.get("accept", "")
    if "text/html" in accept and FRONTEND_FILE.exists():
        return FileResponse(str(FRONTEND_FILE), media_type="text/html")
    
    return {
        "name": "Zaalima Contract Intelligence API",
        "version": "1.0.0",
        "status": "online",
        "dashboard_url": "/dashboard",
        "swagger_docs": "/docs",
        "redoc_docs": "/redoc",
        "sample_contract_url": "/contract/sample"
    }


@app.get("/dashboard", tags=["System"], summary="Interactive Web Dashboard")
async def dashboard():
    """Serves the interactive Zaalima Contract Intelligence frontend."""
    if FRONTEND_FILE.exists():
        return FileResponse(str(FRONTEND_FILE), media_type="text/html")
    return HTMLResponse("<h1>Frontend index.html not found</h1>", status_code=404)


@app.get("/health", tags=["System"], summary="Comprehensive Health Check")
async def health():
    """Returns operational status of OCR, SpaCy NER, and PyTorch/CUDA."""
    import torch
    ocr_status = is_ocr_available()
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU"

    model_dir = PROJECT_ROOT / "models" / "legal_roberta_clause_classifier"
    model_installed = (model_dir / "model.safetensors").exists()

    return {
        "status": "healthy",
        "service": "Zaalima Contract Intelligence",
        "components": {
            "ocr": {
                "available": ocr_status["available"],
                "tesseract": ocr_status["tesseract"],
                "poppler": ocr_status["poppler"]
            },
            "spacy_ner": {
                "available": True,
                "model": "en_core_web_sm"
            },
            "clause_classifier": {
                "model": "legal_roberta_clause_classifier",
                "available": model_installed,
                "device": device_name
            }
        }
    }