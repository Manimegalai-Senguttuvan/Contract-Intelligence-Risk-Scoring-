# Zaalima — Complete Project Documentation

> **Single-Source Technical Manual** covering Overview, Architecture, Codebase Walkthrough, ML/NLP & Mathematical Foundations, REST API Reference, Setup & Deployment, Prepared Sample Documents, Limitations, and Technical Interview Prep.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Repository Branches & Current State](#2-repository-branches--current-state)
3. [Technology Stack & Alternatives](#3-technology-stack--alternatives)
4. [System Architecture & Data Flow](#4-system-architecture--data-flow)
5. [Codebase Breakdown (File by File)](#5-codebase-breakdown-file-by-file)
6. [ML, NLP & Risk Scoring Algorithms](#6-ml-nlp--risk-scoring-algorithms)
7. [REST API Reference](#7-rest-api-reference)
8. [Installation, Running, Docker & Testing](#8-installation-running-docker--testing)
9. [Prepared Sample Contracts for Analysis](#9-prepared-sample-contracts-for-analysis)
10. [Challenges, Limitations & Future Improvements](#10-challenges-limitations--future-improvements)
11. [Technical Interview Pitch & Key Q&A](#11-technical-interview-pitch--key-qa)

---

## 1. Project Overview

### What Problem Does Zaalima Solve?
Manual review of commercial legal contracts (MSAs, SaaS subscriptions, NDAs, vendor agreements) is slow, expensive, and prone to human oversight. Critical contractual risks—such as uncapped financial liability, non-compete covenants, short termination notice windows, or missing governing law—can create major legal and financial exposure if missed.

### Core Capabilities
**Zaalima** is an automated contract intelligence platform that runs an end-to-end multi-stage pipeline:
1. **Multi-Format Document Ingestion & OCR**: Accepts `.pdf`, `.docx`, `.txt`, and image formats (`.png`, `.jpg`, `.jpeg`, `.tiff`). Uses Poppler (`pdf2image`) and Tesseract OCR for scanned PDFs/images, and `python-docx` for Word documents.
2. **Named Entity & Metadata Extraction**: Uses SpaCy (`en_core_web_sm`) combined with legal regex heuristics to extract Contracting Parties (`party_1`, `party_2`), Start/End Dates, Contract Value, Jurisdiction, Contract Duration, Termination Clause, Notice Period, and Service Scope.
3. **41-Class CUAD Clause Classification**: Combines a fine-tuned **Legal-RoBERTa** (`saibo/legal-roberta-base`) multi-label sequence classifier trained on the CUAD v1 dataset with `CUAD_KEYWORDS` pattern recognition.
4. **Deterministic Legal Risk Quantification**: Evaluates detected clauses and metadata gaps against `CLAUSE_RISK_MAP` to output a calibrated `5–95` risk score, severity tier (`Low`, `Medium`, `High`), risk flags, positive mitigating factors, and actionable negotiation recommendations.
5. **Interactive Web Dashboard & REST API**: Exposed via FastAPI with OpenAPI/Swagger (`/docs`), ReDoc (`/redoc`), Postman collections, and a standalone web dashboard (`frontend/index.html`).

---

## 2. Repository Branches & Current State

Understanding the two main branches in `C:\Zaalima\ContractIntelligence` is essential before running or modifying code:

| Feature / Component | `Manimegalai-Final` Branch | `main` Branch (Currently Checked Out) |
| :--- | :--- | :--- |
| **API Entrypoint (`api/main.py`)** | Serves `/` & `/dashboard`, `/health` (with CUDA/OCR/model status), includes `/contract/*` router | Serves `/` (`frontend/index.html`), `/health`, includes `/api/*` router |
| **Contract Routes (`api/routes/contract.py`)** | `/contract/sample`, `/contract/analyze`, `/contract/analyze-text`, `/contract/ocr`, `/contract/ner`, `/contract/risk`, `/contract/upload` | `POST /api/analyze` (PDF upload via `extract_text_from_raw_pdf` + `extract_entities_from_text`, static `78/100` mock risk score) |
| **OCR Pipeline** | `src/extraction/ocr.py` (`.pdf`, `.docx`, `.txt`, `.png`, `.jpg`, `.tiff` + dynamic Tesseract/Poppler resolution) | `src/ocr/OCR_Pipeline.py` (`.pdf` only via `.env` paths) |
| **NER Engine** | `src/extraction/ner.py` (`extract_contract_information`) | `src/ner/baseline_ner.py` (`extract_entities_from_text`) |
| **Risk Scoring & Legal-RoBERTa** | `src/risk_scoring/risk_score.py` (fully implemented inference + `calculate_risk_score`) | `src/risk_scoring/risk_score.py` is currently empty (0 bytes) |
| **Automated API Tests** | `tests/test_api_endpoints.py` | Not present on `main` |

> **Note:** Sections 4–8 below document the complete production architecture implemented on `Manimegalai-Final`, while also noting the `main` branch routes where they differ.

---

## 3. Technology Stack & Alternatives

| Layer | Technology / Library | Purpose in Zaalima | Key Files | Alternative Technologies |
| :--- | :--- | :--- | :--- | :--- |
| **Language** | Python 3.11 | Core runtime across API, NLP, OCR, and training | Entire repository | Node.js (API), Go |
| **Web Framework** | FastAPI + Uvicorn | Async REST API, Pydantic validation, auto Swagger/OpenAPI docs | `api/main.py`, `api/routes/contract.py` | Flask, Django REST Framework |
| **OCR & PDF** | Tesseract OCR, Poppler (`pdf2image`), Pillow | Rasterize PDF pages at 200–300 DPI and extract text from scanned docs/images | `src/extraction/ocr.py`, `src/ocr/OCR_Pipeline.py` | AWS Textract, Azure Document Intelligence, EasyOCR, PaddleOCR |
| **Word Parsing** | `python-docx` | Extract paragraph and table text directly from `.docx` XML | `src/extraction/ocr.py` | `docx2txt`, Pandoc |
| **NER** | SpaCy (`en_core_web_sm`) + `re` | Statistical entity extraction (`ORG`, `PERSON`, `DATE`, `GPE`, `MONEY`) + legal preamble rules | `src/extraction/ner.py`, `src/ner/baseline_ner.py` | HuggingFace NER (`dslim/bert-base-NER`), Flair, NLTK |
| **Deep Learning** | PyTorch, HuggingFace `transformers`, `safetensors` | Fine-tuning and multi-label inference of `saibo/legal-roberta-base` | `src/training/train.py`, `train2.py`, `src/risk_scoring/risk_score.py` | TensorFlow, ONNX Runtime, JAX |
| **Data & Metrics** | `datasets`, `pandas`, `scikit-learn`, `numpy` | CUAD preprocessing, Arrow tokenization, Micro/Macro F1 & precision/recall | `src/preprocessing/prepare_dataset.py`, `src/training/evaluate.py` | PyArrow direct, Polars |
| **Frontend** | HTML5, CSS3, Vanilla JS | Single-page interactive contract upload & risk visualization UI | `frontend/index.html` | React, Next.js, Streamlit |
| **Containerization** | Docker (`python:3.11-slim`) | Packages Debian `tesseract-ocr`, `poppler-utils`, and Python environment | `Dockerfile`, `.dockerignore` | Kubernetes, Podman |
| **API Testing** | Postman & Starlette `TestClient` | Automated endpoint validation and regression testing | `postman/`, `tests/test_api_endpoints.py` | Pytest + HTTPX, Bruno |

---

## 4. System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Client["Client Layer"]
        UI["Web Dashboard (frontend/index.html)"]
        Postman["Postman / cURL / TestClient"]
    end

    subgraph API["FastAPI Gateway (api/main.py & api/routes/contract.py)"]
        Router["REST Endpoints<br/>/contract/analyze, /analyze-text, /ocr, /ner, /risk"]
        Swagger["Swagger (/docs) & ReDoc (/redoc)"]
    end

    subgraph Ingestion["Ingestion & Extraction Engine"]
        OCR["src/extraction/ocr.py<br/>(Tesseract + Poppler + python-docx)"]
        NER["src/extraction/ner.py<br/>(SpaCy en_core_web_sm + Regex)"]
    end

    subgraph Intelligence["ML & Risk Scoring Engine"]
        Classifier["src/risk_scoring/risk_score.py<br/>(CUAD_KEYWORDS + Legal-RoBERTa)"]
        Model[("models/legal_roberta_clause_classifier/<br/>model.safetensors")]
        RiskEngine["calculate_risk_score()<br/>(CLAUSE_RISK_MAP + Metadata Rules)"]
    end

    subgraph Offline["Offline CUAD v1 Training Pipeline"]
        Raw["dataset/raw/cuad_clean.csv"]
        Prep["src/preprocessing/prepare_dataset.py"]
        Tok["src/training/tokenize_dataset.py"]
        Train["src/training/train.py / train2.py"]
        Eval["output/evaluation/metrics.json"]
    end

    UI -->|Multipart File / JSON| Router
    Postman -->|HTTP| Router
    Router -.-> Swagger
    Router -->|PDF, DOCX, Image, TXT| OCR
    OCR -->|Extracted Text| NER
    Router -->|Raw Text| NER
    NER -->|contract_information + entities| RiskEngine
    NER -->|Text| Classifier
    Classifier <-->|Lazy Singleton Load| Model
    Classifier -->|detected_clauses| RiskEngine
    RiskEngine -->|JSON Response| Router --> UI

    Raw --> Prep --> Tok --> Train --> Model
    Train --> Eval
```

### Execution Flow (Step by Step)
1. **Startup**: FastAPI mounts CORS middleware and serves `frontend/index.html` at `/` and `/dashboard`. Heavy ML assets (SpaCy `en_core_web_sm` and Legal-RoBERTa `model.safetensors`) use lazy-loading singletons (`_nlp_instance`, `_model`, `_tokenizer`) so startup is fast and weights are cached in memory after the first call.
2. **Input**: Client uploads a file to `POST /contract/analyze` (`.pdf`, `.docx`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.tiff`) or sends JSON to `POST /contract/analyze-text`.
3. **Text Extraction (`ocr.py`)**: Uploaded bytes are written to an isolated temporary directory (`tempfile.mkdtemp()`, deleted in `finally`). PDFs rasterize at 200 DPI via Poppler and run through Tesseract OCR; `.docx` reads XML paragraphs/tables; images run through Tesseract; `.txt` reads UTF-8.
4. **Entity & Metadata Extraction (`ner.py`)**: `extract_contract_information()` extracts named entities and applies priority regex cascades for counterparty isolation (`party_1`, `party_2`), dates, calendar duration, monetary value, jurisdiction, termination sentence, notice period, and service description.
5. **Clause Classification (`risk_score.py`)**: `classify_clauses()` runs fast regex scanning (`CUAD_KEYWORDS`) plus Legal-RoBERTa inference over the first 10 significant segmented chunks (`max_length=256`, `torch.no_grad()`, sigmoid probabilities $\ge 0.5$).
6. **Risk Quantification (`risk_score.py`)**: `calculate_risk_score()` starts at a base score of `20`, applies clause risk weights and credits from `CLAUSE_RISK_MAP`, evaluates metadata deficiencies, clamps the score between `5` and `95`, assigns `Low` / `Medium` / `High`, and returns sorted risk factors + recommendations.

---

## 5. Codebase Breakdown (File by File)

### API & Frontend Layer
- **`api/main.py`**: Initializes FastAPI (`title="Zaalima - Contract Intelligence API"` on `Manimegalai-Final`), adds permissive `CORSMiddleware`, mounts `contract_router`, serves `frontend/index.html` at `/` and `/dashboard`, and exposes `/health` diagnostics (OCR availability, SpaCy model, CUDA device, `model.safetensors` presence).
- **`api/routes/contract.py`**: Defines Pydantic schemas (`TextAnalysisRequest`, `RiskFactorItem`, `RiskAnalysisResponse`, `ContractInfoModel`, `ClauseItem`, `EntityItem`, `FullAnalysisResponse`) and orchestrates `/contract/sample`, `/contract/analyze`, `/contract/analyze-text`, `/contract/ocr`, `/contract/ner`, `/contract/risk`, and `/contract/upload`. *(On `main`, exposes `POST /api/analyze` for PDFs.)*
- **`frontend/index.html`**: Self-contained HTML/CSS/JS dashboard for uploading files or testing sample contracts, visualizing risk scores, parties, dates, jurisdiction, and detected clauses.

### Extraction & Intelligence Layer (`src/`)
- **`src/extraction/ocr.py`**: Cross-platform binary auto-discovery (`resolve_tesseract_path()`, `resolve_poppler_path()` checking env vars, `PATH`, Windows `Program Files`, and Linux `/usr/bin`) plus `extract_text_from_file()`.
- **`src/ocr/OCR_Pipeline.py`**: Standalone PDF OCR module (`extract_text_from_raw_pdf()`, `save_processed_json()`) reading `POPPLER_BIN_PATH` and `TESSERACT_EXE_PATH` from `.env` (used by `main` branch `api/routes/contract.py`).
- **`src/extraction/ner.py`**: Lazy-cached SpaCy `en_core_web_sm` loader (`get_nlp()`), ordinal date parser (`parse_date_string()`), `NUMBER_WORDS` converter, and `extract_contract_information()`. Prioritizes clean SpaCy `ORG`/`PERSON` entities (filtering generic terms like `agreement`, `client`, `vendor`) with preamble regex fallback.
- **`src/extraction/clause_extraction.py`**: Re-export wrapper (`extract_clauses_from_text()`) delegating to `src/risk_scoring/risk_score.py`.
- **`src/risk_scoring/risk_score.py`**: Core ML + Risk engine containing `CLAUSE_RISK_MAP`, `CUAD_KEYWORDS`, `load_model_and_tokenizer()`, `segment_into_clauses()`, `classify_clauses()`, `calculate_risk_score()`, and `analyze_contract_intelligence()`.

### Dataset, Training & Evaluation Layer (`src/preprocessing/`, `src/training/`)
- **`src/preprocessing/convert.py` & `clean.py`**: Converts raw CUAD v1 JSON (`dataset/data.zip`) into `dataset/raw/cuad_clean.csv`.
- **`src/preprocessing/prepare_dataset.py`**: Cleans `cuad_clean.csv`, deduplicates by `["contract_id", "clause_type", "clause_text", "answer_start", "answer_end"]`, groups identical answer spans into multi-label lists, builds 41-element binary multi-hot label vectors (`create_label_vector()`), and exports `dataset/processed/{train,validation,test,labels}.json`.
- **`src/training/tokenize_dataset.py`**: Uses `AutoTokenizer.from_pretrained("saibo/legal-roberta-base")` with `MAX_LENGTH = 256`, converts integer label vectors to floats, and saves tokenized Arrow datasets to `dataset/tokenized/`.
- **`src/training/train.py`**: Standard HuggingFace `Trainer` fine-tuning `AutoModelForSequenceClassification` (`saibo/legal-roberta-base`, `problem_type="multi_label_classification"`, `BATCH_SIZE=4`, `GRADIENT_ACCUMULATION_STEPS=8`, `EPOCHS=3`, `LEARNING_RATE=2e-5`).
- **`src/training/train2.py`**: Enhanced training script implementing `MultiLabelFocalLoss`, `CustomTrainer`, and `optimize_thresholds()` (sweeping thresholds across `np.linspace(0.3, 0.8, 12)` per class on the validation set).
- **`src/training/evaluate.py`**: Runs holdout test evaluation and writes `output/evaluation/metrics.json` and `output/evaluation/classification_report.txt`.

---

## 6. ML, NLP & Risk Scoring Algorithms

### 6.1 Multi-Label Classification Formulation
A single legal paragraph often triggers multiple obligations simultaneously (e.g., `Termination For Convenience` + `Notice Period To Terminate Renewal`). Using Softmax would force probabilities to sum to 1 and suppress co-occurring clauses.

Instead, each clause chunk $x$ is mapped to an independent 41-dimensional Bernoulli vector via element-wise Sigmoid activation:
$$\hat{y}_k = \sigma(z_k) = \frac{1}{1 + e^{-z_k}}, \quad k \in \{1, \dots, 41\}$$

During inference (`classify_clauses`), clauses with $\hat{y}_k \ge 0.5$ are flagged alongside `CUAD_KEYWORDS` matches.

### 6.2 Loss Functions (`train.py` vs. `train2.py`)
1. **Binary Cross-Entropy with Logits (`train.py`)**: Uses HuggingFace's built-in `BCEWithLogitsLoss` when `problem_type="multi_label_classification"`.
2. **Multi-Label Focal Loss (`train2.py`)**: Implemented in `MultiLabelFocalLoss(gamma=2.0)` to down-weight abundant easy negatives and concentrate gradients on sparse legal clauses:
   $$\mathcal{L}_{\text{Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
   where $p_t = y \cdot \sigma(z) + (1 - y) \cdot (1 - \sigma(z))$.

### 6.3 Test Set Evaluation Results (`output/evaluation/`)
Recorded at threshold `0.50` across **1,544** positive test label instances in `classification_report.txt` and `metrics.json`:

| Metric | Score | High-Performing Classes (`F1`) |
| :--- | :--- | :--- |
| **Micro Precision** | **0.9392 (93.92%)** | `Governing Law` (**1.00**), `Parties` (**0.99**) |
| **Micro Recall** | **0.5104 (51.04%)** | `Insurance` (**0.98**), `Document Name` (**0.98**) |
| **Micro F1** | **0.6614 (66.14%)** | `Agreement Date` (**0.91**), `Audit Rights` (**0.90**) |
| **Macro Precision** | **0.2737 (27.37%)** | `Cap On Liability` (**0.90**), `Expiration Date` (**0.86**) |
| **Macro Recall** | **0.2471 (24.71%)** | `Anti-Assignment` (**0.85**), `License Grant` (**0.82**) |
| **Macro F1** | **0.2567 (25.67%)** | `Revenue/Profit Sharing` (**0.76**), `Renewal Term` (**0.58**) |
| **Exact Match** | **0.4924 (49.24%)** | — |

> **Why Micro vs. Macro diverges:** Common clauses appear frequently and achieve 0.76–1.00 F1, yielding 93.92% Micro Precision. Rare tail classes (e.g., `Price Restrictions` with support = 2, `Joint Ip Ownership` with support = 5) scored 0.00 under the uniform `0.50` threshold, lowering the unweighted Macro average.

### 6.4 Quantitative Risk Scoring Matrix (`calculate_risk_score`)
Starting from `base_score = 20`, the engine applies deterministic adjustments and clamps the output:
$$\text{Risk Score} = \max\left(5,\; \min\left(95,\; 20 + \sum \text{Clause Weights} + \sum \text{Metadata Rules}\right)\right)$$

| Trigger Condition | Severity | Score Impact | Category |
| :--- | :--- | :--- | :--- |
| `Uncapped Liability` | `HIGH` | **+25** | Liability |
| `Liquidated Damages` | `HIGH` | **+18** | Financial |
| `Non-Compete` | `HIGH` | **+18** | Restrictive Covenant |
| `Covenant Not To Sue` | `HIGH` | **+15** | Dispute Resolution |
| Short Notice Period (`< 15 days`) | `HIGH` | **+15** | Termination |
| Unidentified Parties (`party_1` & `party_2` missing) | `HIGH` | **+15** | Enforceability |
| `Exclusivity` / `Ip Ownership Assignment` | `MEDIUM` | **+12** each | Commercial / IP |
| `Joint Ip Ownership`, `No-Solicit Of Customers`, `Price Restrictions`, `Minimum Commitment`, `Most Favored Nation` | `MEDIUM` | **+10** each | IP / Covenant / Pricing / Commercial |
| Missing Notice Period / Missing Jurisdiction / Indefinite Term | `MEDIUM` | **+10** each | Termination / Governance / Duration |
| `No-Solicit Of Employees`, `Termination For Convenience`, `Change Of Control` | `MEDIUM` | **+8** each | Covenant / Termination / Governance |
| `Audit Rights`, `Warranty Duration` | `LOW` | **+5** each | Compliance / Warranty |
| `Cap On Liability` present | `LOW` | **-5** (Credit) | Liability |
| `Governing Law` / Clear Jurisdiction present | `LOW` | **-5** (Credit) | Governance |
| Notice Period $\ge 30$ days | `LOW` | **-5** (Credit) | Termination |

**Risk Tiers:**
- **5 – 35**: `Low` (Balanced terms, minimal exposure)
- **36 – 68**: `Medium` (Moderate liabilities or restrictive covenants; legal review recommended)
- **69 – 95**: `High` (Severe exposure such as uncapped liability, non-competes, or short notice; negotiation advised)

---

## 7. REST API Reference

### Endpoints on `Manimegalai-Final`

| Method | Path | Content-Type | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | `text/html` / `application/json` | Serves `frontend/index.html` to browsers or API status JSON |
| `GET` | `/dashboard` | `text/html` | Serves `frontend/index.html` |
| `GET` | `/health` | `application/json` | Returns OCR (`tesseract`, `poppler`), SpaCy, CUDA device, and model readiness |
| `GET` | `/contract/sample` | `application/json` | Returns built-in Master Services Agreement sample text |
| `POST` | `/contract/analyze` | `multipart/form-data` | Full OCR + NER + Clause Classification + Risk Score for `.pdf`, `.docx`, `.txt`, `.png`, `.jpg`, `.jpeg`, `.tiff` |
| `POST` | `/contract/analyze-text` | `application/json` | Full NER + Clause Classification + Risk Score on `{"text": "..."}` |
| `POST` | `/contract/ocr` | `multipart/form-data` | Standalone text extraction + page count |
| `POST` | `/contract/ner` | `application/json` | Standalone SpaCy NER + contract metadata (`{"text": "..."}`) |
| `POST` | `/contract/risk` | `application/json` | Standalone clause detection + risk score (`{"text": "..."}`) |
| `POST` | `/contract/upload` | `multipart/form-data` | Legacy format validation endpoint |

### Endpoints on Currently Checked-Out `main` Branch
- `GET /` — Serves `frontend/index.html`
- `GET /health` — Returns `{"status": "healthy"}`
- `POST /api/analyze` — Accepts PDF upload (`file`), extracts text via `extract_text_from_raw_pdf`, extracts entities via `extract_entities_from_text`, and returns structured contract metadata.

### Example cURL Requests
```bash
# Analyze uploaded PDF or DOCX (Manimegalai-Final)
curl -X POST "http://127.0.0.1:8000/contract/analyze" \
  -F "file=@sample_contracts/03_high_risk_vendor_contract.pdf"

# Analyze raw JSON text payload (Manimegalai-Final)
curl -X POST "http://127.0.0.1:8000/contract/analyze-text" \
  -H "Content-Type: application/json" \
  -d @sample_contracts/05_api_text_payload.json

# Analyze uploaded PDF on main branch
curl -X POST "http://127.0.0.1:8000/api/analyze" \
  -F "file=@sample_contracts/01_low_risk_msa.pdf"
```

---

## 8. Installation, Running, Docker & Testing

### 8.1 Local Prerequisites
1. **Python 3.11** + packages in `requirements.txt` (`pip install -r requirements.txt`)
2. **SpaCy English Model**: `python -m spacy download en_core_web_sm`
3. **Tesseract OCR** (e.g., `C:\Program Files\Tesseract-OCR\tesseract.exe` on Windows or `tesseract-ocr` on Linux)
4. **Poppler** (e.g., `C:\Program Files\poppler-26.09.0\Library\bin` on Windows or `poppler-utils` on Linux)

### 8.2 Launch Local Server
From `C:\Zaalima\ContractIntelligence`:
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
- **Dashboard**: `http://127.0.0.1:8000/`
- **Swagger UI**: `http://127.0.0.1:8000/docs`
- **ReDoc**: `http://127.0.0.1:8000/redoc`

### 8.3 Docker Deployment
`Dockerfile` builds from `python:3.11-slim`, installs `poppler-utils` and `tesseract-ocr`, installs `requirements.txt`, exposes port `8000`, and starts Uvicorn:
```bash
docker build -t zaalima-contract-ai .
docker run -p 8000:8000 zaalima-contract-ai
```

### 8.4 Automated Tests & Postman
- **Postman Collection**: Located in `postman/Contract_Intelligence_API.postman_collection.json` and `postman/workspace.postman_environment.json`.
- **Integration Suite (`Manimegalai-Final`)**: Run `python tests/test_api_endpoints.py` (uses Starlette `TestClient(app)` to verify `/health`, `/`, `/dashboard`, `/contract/sample`, `/contract/analyze-text`, `/contract/analyze`, and invalid extension rejections).

---

## 9. Prepared Sample Contracts for Analysis

Ready-to-test files have been generated in `sample_contracts/`:

| File | Format | Purpose & Expected Risk |
| :--- | :--- | :--- |
| `sample_contracts/01_low_risk_msa.pdf` | PDF (200 DPI) | Balanced Master Services Agreement (**Low Risk**, 1,868 chars verified via OCR) |
| `sample_contracts/01_low_risk_msa.txt` | Plain Text | Identical text baseline for fast non-OCR testing |
| `sample_contracts/02_medium_risk_saas_agreement.docx` | Word (`.docx`) | SaaS Agreement with Exclusivity, IP Assignment, Change of Control, Audit Rights (**Medium Risk**, 20 paragraphs, 1 table) |
| `sample_contracts/03_high_risk_vendor_contract.pdf` | PDF (200 DPI) | Uncapped Liability, Liquidated Damages, 5-yr Non-Compete, 7-day notice, missing jurisdiction (**High Risk**, 2,054 chars verified via OCR) |
| `sample_contracts/03_high_risk_vendor_contract.txt` | Plain Text | Plain-text version of the high-risk agreement |
| `sample_contracts/04_scanned_nda_contract.png` | Image (`.png`) | Scanned Mutual NDA testing image OCR (**878 chars verified via OCR**) |
| `sample_contracts/05_api_text_payload.json` | JSON | Ready-to-send payload for `POST /contract/analyze-text` |

---

## 10. Challenges, Limitations & Future Improvements

### Observed Technical Challenges & Solutions
1. **Cross-Platform OCR Paths**: Hardcoded Windows paths break in Linux Docker containers. Solved in `src/extraction/ocr.py` using `resolve_tesseract_path()` and `resolve_poppler_path()` to probe environment variables, `PATH`, Windows defaults, and Linux `/usr/bin` paths.
2. **Severe Class Imbalance in CUAD**: Rare clauses represent a tiny fraction of paragraphs. Addressed in `src/training/train2.py` with `MultiLabelFocalLoss(gamma=2.0)` and per-class threshold optimization (`optimize_thresholds()`).
3. **Counterparty Preamble Over-Matching**: Naive regex patterns captured `"with offices in..."` inside party names. Resolved in `src/extraction/ner.py` by prioritizing SpaCy `ORG`/`PERSON` entities, filtering boilerplate words (`agreement`, `client`, `vendor`), and tightening preamble regex delimiters.

### Current Limitations & Future Roadmap
- **256-Token Chunk Limit & 10-Chunk Inference Cap**: `tokenize_dataset.py` and `classify_clauses()` truncate chunks to `max_length=256` and evaluate up to the first 10 chunks (`segment_into_clauses(text)[:10]`). Long contracts could be covered completely using overlapping sliding-window batching across all sections or Longformer/BigBird backbones.
- **Synchronous OCR Blocking**: Multi-page 200–300 DPI PDF rasterization runs synchronously per HTTP request; production scaling should offload heavy OCR jobs to Celery/Redis background workers or try direct embedded-text PDF extraction (`pypdf`/`pdfplumber`) before invoking Tesseract.
- **Uniform `0.5` Threshold in Default Inference**: Persisting and loading per-class thresholds calibrated by `optimize_thresholds()` from `train2.py` would improve recall on rare clauses (`Price Restrictions`, `Joint Ip Ownership`, `Uncapped Liability`).

---

## 11. Technical Interview Pitch & Key Q&A

### 30-Second Summary
> *"I built **Zaalima**, an automated Legal Contract Intelligence platform in Python and FastAPI. It ingests PDFs, Word `.docx`, images, and text via Tesseract OCR and Poppler, extracts counterparties, dates, values, and jurisdictions with SpaCy NER plus regex rules, classifies clauses across 41 CUAD legal categories using a fine-tuned **Legal-RoBERTa** multi-label model (`saibo/legal-roberta-base`), and computes a calibrated risk score (`5–95`) with actionable legal recommendations."*

### Quick Technical Q&A Cheat Sheet
- **Why Multi-Label (`Sigmoid`) instead of Multi-Class (`Softmax`)?**
  Because one clause often satisfies multiple categories simultaneously (e.g., *Termination For Convenience* + *Notice Period*). Sigmoid treats each of the 41 logits independently.
- **Why Focal Loss in `train2.py`?**
  CUAD is heavily imbalanced toward background negatives and common clauses. Focal loss multiplies BCE loss by $(1 - p_t)^\gamma$ ($\gamma = 2.0$), shrinking easy-example gradients and focusing updates on hard minority clauses.
- **Why hybrid `CUAD_KEYWORDS` + `Legal-RoBERTa` in `risk_score.py`?**
  Rule patterns provide instant deterministic recall on explicit phrases while Legal-RoBERTa handles semantic variations and provides graceful fallback even if model weights aren't present on CPU-only environments.
- **How do you explain 93.92% Micro Precision vs. 25.67% Macro F1?**
  Frequent commercial clauses (*Governing Law* 1.00, *Parties* 0.99, *Cap On Liability* 0.90, *Audit Rights* 0.90) perform very reliably at threshold 0.50, making flagged alerts 94% accurate. Rare tail clauses with very low test support lowered the unweighted macro average.
- **Why rule-based risk scoring instead of letting an LLM pick the risk score?**
  Deterministic `CLAUSE_RISK_MAP` weights and metadata rules guarantee repeatability, auditability, zero hallucination in risk numbers, and direct traceability to legal recommendations.
