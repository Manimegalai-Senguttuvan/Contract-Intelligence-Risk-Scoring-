# Zaalima — REST API Reference Specification

## Base URLs
- **Local Development**: `http://127.0.0.1:8000`
- **Docker Container**: `http://localhost:8000`
- **Interactive Swagger UI**: `http://127.0.0.1:8000/docs`
- **ReDoc Documentation**: `http://127.0.0.1:8000/redoc`

---

## Endpoint Summary

| Path | Method | Content-Type | Description |
| :--- | :--- | :--- | :--- |
| [`/health`](#1-system-health-check) | `GET` | N/A | Service health diagnostic & hardware info |
| [`/`](#2-root--dashboard-view) | `GET` | `text/html` or `application/json` | Dashboard UI or API metadata |
| [`/dashboard`](#2-root--dashboard-view) | `GET` | `text/html` | Serves the Classical Web UI |
| [`/contract/sample`](#3-get-sample-contract) | `GET` | `application/json` | Provides standard test commercial agreement |
| [`/contract/analyze`](#4-analyze-uploaded-contract-file) | `POST` | `multipart/form-data` | Full OCR, NER, Clause & Risk analysis on file |
| [`/contract/analyze-text`](#5-analyze-contract-text) | `POST` | `application/json` | Full analysis on raw text JSON payload |
| [`/contract/ocr`](#6-standalone-ocr-extraction) | `POST` | `multipart/form-data` | Standalone text extraction on file |
| [`/contract/ner`](#7-standalone-ner-extraction) | `POST` | `application/json` | Standalone SpaCy entity & metadata extraction |
| [`/contract/risk`](#8-standalone-risk-assessment) | `POST` | `application/json` | Standalone legal risk scoring |
| [`/contract/upload`](#9-legacy-upload-validation) | `POST` | `multipart/form-data` | Legacy file validation endpoint |

---

## Detailed Endpoint Specifications

### 1. System Health Check
`GET /health`

Returns operational status for OCR binaries, the SpaCy NLP pipeline, and PyTorch CUDA hardware.

#### Response (`200 OK`)
```json
{
  "status": "healthy",
  "service": "Zaalima Contract Intelligence",
  "components": {
    "ocr": {
      "available": true,
      "tesseract": true,
      "poppler": true
    },
    "spacy_ner": {
      "available": true,
      "model": "en_core_web_sm"
    },
    "clause_classifier": {
      "model": "legal_roberta_clause_classifier",
      "available": true,
      "device": "NVIDIA GeForce RTX 2050"
    }
  }
}
```

---

### 2. Root / Dashboard View
`GET /` or `GET /dashboard`

- **If `Accept: text/html`**: Returns the Classical Single-Page Dashboard (`frontend/index.html`).
- **If `Accept: application/json`**: Returns API root metadata:

```json
{
  "name": "Zaalima Contract Intelligence API",
  "version": "1.0.0",
  "status": "online",
  "dashboard_url": "/dashboard",
  "swagger_docs": "/docs",
  "redoc_docs": "/redoc",
  "sample_contract_url": "/contract/sample"
}
```

---

### 3. Get Sample Contract
`GET /contract/sample`

Provides a benchmark commercial agreement text for instant testing and demonstration without requiring a local PDF.

#### Response (`200 OK`)
```json
{
  "title": "Master Services Agreement (Sample)",
  "sample_text": "MASTER SERVICES AGREEMENT\n\nThis Master Services Agreement is entered into...",
  "format": "text/plain",
  "description": "Standard balanced commercial contract with parties, dates, liability cap, and notice period."
}
```

---

### 4. Analyze Uploaded Contract File
`POST /contract/analyze`

Accepts a binary document upload (`.pdf`, `.docx`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.tiff`). Runs OCR/parsing, entity recognition, clause classification, and risk scoring.

#### Request (Multipart Form Data)
- `file`: Binary file upload

#### cURL Example
```bash
curl -X POST "http://127.0.0.1:8000/contract/analyze" \
  -F "file=@sample_agreement.pdf"
```

#### Response (`200 OK`)
```json
{
  "status": "success",
  "filename": "sample_agreement.pdf",
  "extraction_method": "OCR (Tesseract + Poppler)",
  "text_length": 3450,
  "contract_information": {
    "party_1": "ABC Technologies Pvt Ltd",
    "party_2": "XYZ Solutions Ltd",
    "starting_date": "January 15, 2026",
    "ending_date": "December 31, 2027",
    "contract_value": "$50,000",
    "jurisdiction": "California",
    "contract_duration": "Approximately 1 year 11 months",
    "termination": "Either party may terminate this Agreement for convenience by providing thirty days written notice.",
    "notice_period": "30 days",
    "service": "cloud infrastructure services"
  },
  "risk_analysis": {
    "risk_score": 25,
    "risk_level": "Low",
    "risk_summary": "Contract contains standard, balanced terms with minimal exposure.",
    "risk_factors_count": 0,
    "risk_factors": [],
    "positive_factors": [
      "Cap On Liability present (Contract includes a defined ceiling limiting total recoverable damages.)",
      "Standard 30-day notice period provides adequate transition time.",
      "Clear counterparties: ABC Technologies Pvt Ltd and XYZ Solutions Ltd.",
      "Governed under laws of California."
    ]
  },
  "clauses": [
    {
      "clause_type": "Cap On Liability",
      "confidence": 0.88,
      "snippet": "...In no event shall either party's aggregate liability exceed total fees paid...",
      "severity": "LOW",
      "category": "Liability",
      "source": "CUAD Pattern Engine"
    },
    {
      "clause_type": "Termination For Convenience",
      "confidence": 0.88,
      "snippet": "...Either party may terminate this agreement for convenience...",
      "severity": "MEDIUM",
      "category": "Termination",
      "source": "CUAD Pattern Engine"
    }
  ],
  "entities": [
    { "text": "January 15, 2026", "label": "DATE", "start": 120, "end": 136 },
    { "text": "ABC Technologies Pvt Ltd", "label": "ORG", "start": 154, "end": 178 }
  ],
  "extracted_text_preview": "MASTER SERVICES AGREEMENT\n\nThis Master Services Agreement..."
}
```

---

### 5. Analyze Contract Text
`POST /contract/analyze-text`

Executes the full pipeline on a raw contract text JSON payload.

#### Request Body (`application/json`)
```json
{
  "text": "This Agreement is entered into on January 15, 2026, by and between ABC Technologies Pvt Ltd (\"Client\") and XYZ Solutions Ltd (\"Provider\"). Provider agrees to provide cloud infrastructure services. Total value is $50,000. Valid until December 31, 2027. Either party may terminate with 30 days notice. Governed by the laws of California."
}
```

#### Response (`200 OK`)
Returns the identical `FullAnalysisResponse` schema documented in Section 4.

---

### 6. Standalone OCR Extraction
`POST /contract/ocr`

Performs document rasterization and OCR without running subsequent NLP or risk scoring.

#### Request (Multipart Form Data)
- `file`: Binary file upload

#### Response (`200 OK`)
```json
{
  "status": "success",
  "filename": "sample_agreement.pdf",
  "page_count": 3,
  "extraction_method": "OCR (Tesseract + Poppler)",
  "character_count": 4812,
  "extracted_text": "--- PAGE 1 ---\nMASTER SERVICES AGREEMENT...\n\n--- PAGE 2 ---\n..."
}
```

---

### 7. Standalone NER Extraction
`POST /contract/ner`

Extracts counterparties, dates, financial values, and SpaCy entity tags from raw text.

#### Request Body (`application/json`)
```json
{
  "text": "This Agreement is between Alpha Corp and Beta LLC. Contract value is $100,000. Governed by California law."
}
```

#### Response (`200 OK`)
```json
{
  "status": "success",
  "contract_information": {
    "party_1": "Alpha Corp",
    "party_2": "Beta LLC",
    "starting_date": null,
    "ending_date": null,
    "contract_value": "$100,000",
    "jurisdiction": "California",
    "contract_duration": null,
    "termination": null,
    "notice_period": null,
    "service": null
  },
  "entities_count": 3,
  "entities": [
    { "text": "Alpha Corp", "label": "ORG", "start": 26, "end": 36 },
    { "text": "Beta LLC", "label": "ORG", "start": 41, "end": 49 },
    { "text": "100,000", "label": "MONEY", "start": 70, "end": 77 }
  ]
}
```

---

### 8. Standalone Risk Assessment
`POST /contract/risk`

Evaluates legal clauses, computes risk scores, and returns flagged factors from raw text.

#### Request Body (`application/json`)
```json
{
  "text": "Provider agrees to uncapped liability under this agreement. Provider shall not compete in any market for 10 years. Liquidated damages of $5,000,000 apply. Client may terminate with 3 days notice."
}
```

#### Response (`200 OK`)
```json
{
  "status": "success",
  "risk_analysis": {
    "risk_score": 95,
    "risk_level": "High",
    "risk_summary": "High-risk terms detected (e.g., uncapped liability, severe non-competes, or short notice). Negotiation strongly advised.",
    "risk_factors_count": 5,
    "risk_factors": [
      {
        "id": "risk_uncapped_liability",
        "title": "Uncapped Liability Identified",
        "severity": "HIGH",
        "category": "Liability",
        "impact": "+25 risk points",
        "description": "Exposes the organization to unlimited financial liability without a defined cap or ceiling.",
        "recommendation": "Negotiate a monetary liability cap tied to fees paid under the contract (e.g. 12 months fees)."
      },
      {
        "id": "risk_short_notice",
        "title": "Short Notice Period (3 days)",
        "severity": "HIGH",
        "category": "Termination",
        "impact": "+15 risk points",
        "description": "Notice period of 3 days is critically short to transition services or dispute termination.",
        "recommendation": "Negotiate a standard notice window of at least 30 to 60 days."
      }
    ],
    "positive_factors": []
  },
  "detected_clauses_count": 3,
  "detected_clauses": [
    {
      "clause_type": "Uncapped Liability",
      "confidence": 0.88,
      "snippet": "...Provider agrees to uncapped liability...",
      "severity": "HIGH",
      "category": "Liability",
      "source": "CUAD Pattern Engine"
    }
  ]
}
```

---

## HTTP Status Codes & Error Responses

| Code | Status | Cause | Schema Example |
| :--- | :--- | :--- | :--- |
| `200` | OK | Request processed successfully | See response schemas above |
| `400` | Bad Request | Unsupported file extension or empty text | `{"detail": "Unsupported file format '.exe'. Allowed formats: PDF, DOCX, TXT, PNG, JPG, TIFF."}` |
| `422` | Unprocessable Entity | OCR yielded zero readable characters | `{"detail": "No text could be extracted from the uploaded document."}` |
| `500` | Internal Server Error | Unhandled processing error during OCR/inference | `{"detail": "Analysis failed: Poppler PDF conversion failed: ..."}` |
