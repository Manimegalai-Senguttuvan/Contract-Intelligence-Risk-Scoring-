# Zaalima — Contract Intelligence & Legal Risk Platform

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.142.0-009688.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%7C%20CUDA%2012.8-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Transformers-Legal--RoBERTa-yellow.svg)](https://huggingface.co/saibo/legal-roberta-base)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ed.svg)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-Proprietary-red.svg)]()

> **Zaalima** is an automated AI platform for commercial contract review, optical character recognition (OCR), named entity recognition (NER), 41-class CUAD clause classification, and legal risk assessment.

---

## Table of Contents
1. [Overview & Value Proposition](#overview--value-proposition)
2. [End-to-End System Architecture](#end-to-end-system-architecture)
3. [Key Features](#key-features)
4. [Technology Stack](#technology-stack)
5. [Repository Structure](#repository-structure)
6. [Getting Started & Installation](#getting-started--installation)
7. [Running the Application](#running-the-application)
8. [API Documentation & Endpoints](#api-documentation--endpoints)
9. [Machine Learning & Model Evaluation](#machine-learning--model-evaluation)
10. [Automated Testing & Postman Suite](#automated-testing--postman-suite)
11. [Docker Deployment](#docker-deployment)
12. [Detailed Documentation Suite](#detailed-documentation-suite)

---

## Overview & Value Proposition

Manual contract review is time-consuming, expensive, and vulnerable to human oversight—particularly for high-liability risks like uncapped damages, short termination windows, restrictive covenants, and missing governing law clauses.

**Zaalima** automates contract analysis through a multi-stage pipeline:
1. **Multi-Format Ingestion**: Ingests scanned PDFs, digital PDFs, Word documents (`.docx`), images (`.png`, `.jpg`), and plain text.
2. **High-Accuracy OCR**: Employs Tesseract OCR v5.5 and Poppler for rasterization and text recovery.
3. **Entity & Metadata Extraction**: Uses SpaCy (`en_core_web_sm`) and domain-specific regex heuristics to identify counterparties, agreement dates, durations, financial values, and jurisdictions.
4. **41-Class CUAD Clause Classification**: Leverages a fine-tuned **Legal-RoBERTa** multi-label transformer trained on the Stanford/Atticus Contract Understanding Dataset (CUAD).
5. **Legal Risk Quantification**: Evaluates detected clauses against a 41-clause weighted risk matrix and metadata rules to output a calibrated 0–100 risk score with actionable mitigation recommendations.
6. **Executive Web Interface**: Presents findings through a classical judicial-themed single-page dashboard with animated risk gauges, clause cards, entity pills, and raw text preview.

---

## End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Client["Client Layer"]
        UI["Web Dashboard (frontend/index.html)"]
        Postman["Postman Suite / API Client"]
    end

    subgraph Gateway["API Gateway (FastAPI / Uvicorn)"]
        Router["api/main.py"]
        ContractRoute["api/routes/contract.py"]
        Swagger["OpenAPI / Swagger Docs (/docs)"]
    end

    subgraph Pipeline["Ingestion & Extraction Engine"]
        OCR["src/extraction/ocr.py<br/>(Tesseract OCR + Poppler + python-docx)"]
        NER["src/extraction/ner.py<br/>(SpaCy en_core_web_sm + Regex Engine)"]
    end

    subgraph Intelligence["Legal Intelligence & Modeling"]
        Classifier["src/risk_scoring/risk_score.py<br/>(Legal-RoBERTa 41 CUAD Classes)"]
        RiskEngine["src/risk_scoring/risk_score.py<br/>(Risk Matrix & Scoring Engine)"]
        ModelWeights[("models/legal_roberta_clause_classifier/<br/>model.safetensors")]
    end

    subgraph DatasetPipeline["Offline Training & Preprocessing"]
        RawCUAD[("dataset/data.zip<br/>(CUAD v1 JSON)")]
        Preprocessor["src/preprocessing/prepare_dataset.py"]
        Tokenizer["src/training/tokenize_dataset.py"]
        Trainer["src/training/train.py / train2.py"]
        EvalReport["output/evaluation/metrics.json"]
    end

    UI -->|Multipart Upload / JSON| Router
    Postman -->|HTTP Requests| Router
    Router --> ContractRoute
    Router -.-> Swagger

    ContractRoute -->|PDF / Word / Image| OCR
    ContractRoute -->|Raw Text| NER
    OCR -->|Extracted Text| NER
    NER -->|Structured Entities + Text| Classifier
    Classifier <-->|Weights & Config| ModelWeights
    Classifier -->|Detected Clauses| RiskEngine
    RiskEngine -->|JSON Report| ContractRoute
    ContractRoute -->|Final Payload| UI

    RawCUAD --> Preprocessor --> Tokenizer --> Trainer --> ModelWeights
    Trainer --> EvalReport
```

---

## Key Features

- **Cross-Platform OCR Auto-Discovery**: Automatically locates Tesseract OCR and Poppler binaries across Windows (`C:\Program Files\...`), Linux containers (`/usr/bin/...`), or system `PATH`.
- **Hybrid Clause Classification**: Combines fine-tuned Legal-RoBERTa deep learning inference with deterministic CUAD pattern matching for sub-second, highly calibrated clause recognition.
- **Quantitative Legal Risk Engine**: Computes risk exposure on a 0–100 scale:
  - **Low Risk (0–35)**: Standard commercial terms, balanced obligations.
  - **Medium Risk (36–68)**: Restrictive covenants, audit rights, short notice.
  - **High Risk (69–100)**: Uncapped liability, liquidated damages, indefinite terms.
- **Interactive Classical Dashboard**: Clean, responsive UI with judicial aesthetic (navy `#182642`, ivory `#fbfaf8`, antique gold `#9a7432`), 1-click sample contract loader, and drag-and-drop file upload.
- **Full OpenAPI/Swagger Integration**: Complete schemas, field descriptions, and interactive API explorer at `/docs`.
- **Git LFS Tracked Weights**: Transformer weights (`model.safetensors` ~788MB) tracked via Git Large File Storage, bypassing GitHub's 100MB limit.

---

## Technology Stack

| Component | Technology | Version | Purpose |
| :--- | :--- | :--- | :--- |
| **Backend Framework** | FastAPI | `0.142.0` | Asynchronous REST API, routing, and Pydantic validation |
| **ASGI Server** | Uvicorn | `0.54.0` | High-performance asynchronous application server |
| **Deep Learning** | PyTorch | `2.11.0` (CUDA 12.8) | Model execution, tensor math, and GPU acceleration |
| **Transformers** | Hugging Face | `5.17.0` | Legal-RoBERTa sequence classification & tokenization |
| **NLP & NER** | SpaCy | `3.8.16` | Named entity recognition (`en_core_web_sm`) |
| **OCR Engine** | Tesseract OCR | `v5.5` | Optical character recognition on scanned pages |
| **PDF Rendering** | Poppler | `pdftoppm` | Vector-to-raster PDF page conversion |
| **Word Processing** | python-docx | `1.2.0` | Native `.docx` document and table extraction |
| **Containerization** | Docker / Compose | `3.8` | Containerized Debian build with all system binaries |
| **API Testing** | Postman | `v2.1` | Automated collection with response assertion scripts |

---

## Repository Structure

```text
C:\Zaalima\ContractIntelligence
├── api/                           # API Gateway
│   ├── main.py                    # FastAPI root, CORS, Swagger, dashboard routes
│   └── routes/
│       └── contract.py            # Route handlers (/analyze, /analyze-text, /ocr, /ner, /risk)
├── data/                          # Sample documents & processed benchmarks
├── dataset/                       # CUAD Dataset Pipeline
│   ├── data.zip                   # Raw Stanford CUAD v1 archive
│   ├── raw/                       # Flattened CSVs (cuad_clean.csv)
│   ├── processed/                 # Train, validation, test splits and labels.json
│   └── tokenized/                 # Hugging Face tokenized Arrow datasets
├── docs/                          # Detailed Technical Documentation
│   ├── architecture.md            # Deep architecture specification
│   ├── api_reference.md           # Full REST API endpoint reference
│   └── model_training_and_evaluation.md # Legal-RoBERTa training & metrics
├── frontend/                      # Presentation Layer
│   └── index.html                 # Classical judicial-themed SPA dashboard
├── models/                        # Pre-trained & Fine-Tuned Weights
│   ├── legal_bert_clause_classifier/    # Legal-BERT model artifacts
│   └── legal_roberta_clause_classifier/ # Production Legal-RoBERTa model & config
├── output/                        # Evaluation Reports
│   └── evaluation/                # metrics.json & classification_report.txt
├── postman/                       # Postman Test Suite
│   ├── Contract_Intelligence_API.postman_collection.json
│   └── workspace.postman_environment.json
├── src/                           # Core Machine Learning & Extraction Pipelines
│   ├── extraction/                # OCR, NER, and clause extraction modules
│   │   ├── ocr.py                 # Multi-format document text extraction
│   │   ├── ner.py                 # SpaCy entity & contract metadata extraction
│   │   └── clause_extraction.py   # Clause classification helper
│   ├── risk_scoring/
│   │   └── risk_score.py          # 41-clause risk matrix & 0-100 scoring engine
│   ├── preprocessing/             # CUAD data formatting & deduplication scripts
│   └── training/                  # Tokenization, training, and evaluation scripts
├── tests/                         # Automated Unit & Integration Tests
│   └── test_api_endpoints.py      # 7-endpoint in-memory TestClient suite
├── Dockerfile                     # Multi-stage Debian Docker build
├── docker-compose.yml             # Single-command container deployment
└── requirements.txt               # Python package dependencies
```

---

## Getting Started & Installation

### Prerequisites
- **Python**: Version 3.11+
- **Tesseract OCR**: v5.0+ installed (standard Windows path: `C:\Program Files\Tesseract-OCR\tesseract.exe`)
- **Poppler**: v20+ installed (standard Windows path: `C:\Program Files\poppler-26.09.0\Library\bin`)
- *(Optional)* **NVIDIA GPU** with CUDA 12+ for hardware-accelerated transformer inference.

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/ContractIntelligence.git
cd ContractIntelligence
```

### 2. Set Up Virtual Environment
```bash
py -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

---

## Running the Application

### Method 1: Local Uvicorn Server (Recommended)
```bash
py -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
Once started, access:
- **Interactive Web Dashboard**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/) or [http://127.0.0.1:8000/dashboard](http://127.0.0.1:8000/dashboard)
- **Interactive Swagger UI**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc Documentation**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- **System Health Check**: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

### Method 2: Docker / Docker Compose
Build and run the container with Linux Tesseract and Poppler pre-installed:
```bash
docker compose up --build
```
The app will be available at [http://localhost:8000/](http://localhost:8000/).

---

## API Documentation & Endpoints

| Endpoint | Method | Input Payload | Description |
| :--- | :--- | :--- | :--- |
| `/health` | `GET` | None | System diagnostic health check (OCR, SpaCy, GPU device) |
| `/` or `/dashboard` | `GET` | None | Serves the Classical Web UI dashboard |
| `/contract/sample` | `GET` | None | Returns a standard commercial sample agreement |
| `/contract/analyze` | `POST` | Multipart Form: `file` | Full end-to-end analysis on uploaded document (PDF/Word/Image) |
| `/contract/analyze-text` | `POST` | JSON: `{"text": "..."}` | Full end-to-end analysis on raw contract text |
| `/contract/ocr` | `POST` | Multipart Form: `file` | Standalone OCR text and page count extraction |
| `/contract/ner` | `POST` | JSON: `{"text": "..."}` | Standalone SpaCy NER entity & metadata extraction |
| `/contract/risk` | `POST` | JSON: `{"text": "..."}` | Standalone legal risk assessment & flagged factor list |

### Example cURL Request: Analyze Contract Text
```bash
curl -X POST "http://127.0.0.1:8000/contract/analyze-text" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "This Agreement is entered into on January 15, 2026, by and between ABC Technologies Pvt Ltd and XYZ Solutions Ltd. Provider agrees to uncapped liability. Either party may terminate with 5 days written notice."
  }'
```

---

## Machine Learning & Model Evaluation

### Training Architecture
- **Base Model**: `saibo/legal-roberta-base` (125M parameters, 12 attention heads, 768 hidden dimension)
- **Dataset**: Stanford CUAD v1 (Atticus Contract Understanding Dataset)
- **Problem Type**: Multi-label sequence classification (41 output classes)
- **Loss Function**: Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`) & Multi-Label Focal Loss ($\gamma = 2.0$)
- **Optimization**: AdamW, Learning Rate $2\times 10^{-5}$, Batch Size 4, Gradient Accumulation Steps 8

### Benchmark Evaluation Results (Test Set)
Recorded in `output/evaluation/metrics.json`:

| Metric | Score | Explanation |
| :--- | :--- | :--- |
| **Micro Precision** | **93.92%** | High confidence in identified clauses with minimal false alarms |
| **Micro Recall** | **51.04%** | Conservative threshold ($\tau = 0.5$) prioritizing certainty |
| **Micro F1** | **66.14%** | Harmonic mean across all 41 commercial clause instances |
| **Macro F1** | **25.67%** | Unweighted average penalizing rare, long-tail CUAD categories |
| **Exact Match** | **49.24%** | Percentage of clauses where all 41 labels matched ground truth perfectly |

---

## Automated Testing & Postman Suite

### 1. In-Memory Python Test Suite
Run the 7-endpoint automated test suite:
```bash
py tests/test_api_endpoints.py
```
**Test Coverage**:
- `GET /health` (200 OK, checks OCR, SpaCy, and Model status)
- `GET /` and `GET /dashboard` (Serves HTML and API metadata)
- `GET /contract/sample` (Validates sample agreement length)
- `POST /contract/analyze-text` (Validates full JSON schema, parties, risk score)
- `POST /contract/ner` (Verifies entity counts and metadata)
- `POST /contract/risk` (Verifies high-risk detection on hazardous text)
- `POST /contract/analyze` (Verifies multipart file upload processing)

### 2. Postman Collection
Import the collection and environment into Postman:
1. Open Postman $\to$ **Import**
2. Select `postman/Contract_Intelligence_API.postman_collection.json`
3. Select `postman/workspace.postman_environment.json`
4. Set environment to **Zaalima Local Environment** and click **Run Collection**.

---

## Detailed Documentation Suite

For deeper architectural, API, and training specifications, consult the dedicated documentation in [`docs/`](file:///c:/Zaalima/ContractIntelligence/docs/):
- **[System Architecture Specification](docs/architecture.md)**: Detailed component interactions, data flow, and design patterns.
- **[REST API Reference](docs/api_reference.md)**: Comprehensive schema definitions, HTTP request/response examples, and error handling.
- **[Model Training & Evaluation](docs/model_training_and_evaluation.md)**: Complete mathematical formulas, focal loss derivation, and 41-class risk weighting matrix.

---

## License
Proprietary — All rights reserved © 2026 Zaalima Contract Intelligence.
