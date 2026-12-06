# Zaalima — System Architecture Specification

## 1. System Overview & Design Principles

**Zaalima** is an end-to-end, automated legal contract intelligence platform designed with the following core architectural principles:
- **Decoupled Modularity**: Document ingestion (OCR), information extraction (NER), clause classification, and risk quantification are separated into independent, testable modules.
- **Stateless Microservice**: Core analysis operations are stateless; incoming requests contain all necessary contextual payload data, allowing horizontal scaling across container replicas.
- **Hybrid Intelligence Strategy**: Blends deterministic legal heuristics (regex & rule engines) with probabilistic deep learning (Legal-RoBERTa transformer) to maximize both speed and semantic coverage.
- **Cross-Platform Resilience**: Automatic path resolution and fallback mechanisms ensure runtime stability whether running on bare-metal Windows, Linux workstations, or Docker containers.

---

## 2. Component Architecture & Layered Diagram

```mermaid
graph TD
    subgraph PresentationLayer["Presentation Layer"]
        Dashboard["Classical Judicial Dashboard<br/>(frontend/index.html)"]
        PostmanClient["Postman Automated Suite"]
    end

    subgraph APIGateway["API Gateway & Routing Layer"]
        MainApp["FastAPI Root (api/main.py)<br/>• CORS Middleware<br/>• Static HTML Mount<br/>• OpenAPI / Swagger (/docs)"]
        ContractRouter["REST Router (api/routes/contract.py)<br/>• Pydantic Schema Validation<br/>• Temp File Lifecycle Management"]
    end

    subgraph IngestionPipeline["Ingestion & Extraction Layer"]
        OCRDispatcher["Unified File Dispatcher<br/>(src/extraction/ocr.py)"]
        PopplerTesseract["Poppler + Tesseract OCR<br/>• PDF Rasterization @ 200 DPI<br/>• Scanned Image Text Extraction"]
        DocxParser["python-docx Parser<br/>• Paragraph XML Traversal<br/>• Table Cell Extraction"]
        SpaCyNER["SpaCy Pipeline<br/>(src/extraction/ner.py)<br/>• en_core_web_sm Caching<br/>• Legal Entity Tagging"]
        RegexEngine["Deterministic Legal Parser<br/>• Preamble Counterparty Isolation<br/>• Ordinal Date Parsing & Delta Math"]
    end

    subgraph IntelligenceEngine["Legal Intelligence & Inference Layer"]
        ClauseForwarder["Clause Forwarder<br/>(src/extraction/clause_extraction.py)"]
        RiskEngine["Risk Scoring Engine<br/>(src/risk_scoring/risk_score.py)<br/>• 41 CUAD Keyword Matcher<br/>• In-Memory Singleton Caching"]
        TransformerModel["Legal-RoBERTa Multi-Label Model<br/>(models/legal_roberta_clause_classifier/)<br/>• 125M Parameters, FP32 / CUDA 12.8<br/>• Sigmoid Independent Probs"]
    end

    Dashboard -->|Multipart File / JSON| MainApp
    PostmanClient -->|REST Requests| MainApp
    MainApp --> ContractRouter
    ContractRouter -->|File Uploads| OCRDispatcher
    OCRDispatcher -->|PDFs & Images| PopplerTesseract
    OCRDispatcher -->|Word .docx| DocxParser
    ContractRouter -->|Raw Text Payload| SpaCyNER
    PopplerTesseract -->|Extracted Text| SpaCyNER
    DocxParser -->|Extracted Text| SpaCyNER
    SpaCyNER -->|Entities & Metadata| RegexEngine
    RegexEngine -->|Structured Specs| RiskEngine
    ContractRouter -->|Clauses to Classify| ClauseForwarder
    ClauseForwarder --> RiskEngine
    RiskEngine <-->|Tensor Inference| TransformerModel
    RiskEngine -->|Full Analysis Payload| ContractRouter
    ContractRouter -->|HTTP JSON Response| Dashboard
```

---

## 3. Layer-by-Layer Technical Specification

### 3.1 Ingestion & Extraction Layer (`src/extraction/ocr.py`)
- **Dynamic Binary Discovery**:
  - `resolve_tesseract_path()`: Inspects `TESSERACT_PATH` env variable, searches system `PATH` via `shutil.which("tesseract")`, and checks standard Windows (`C:\Program Files\Tesseract-OCR\tesseract.exe`) and Linux (`/usr/bin/tesseract`) paths.
  - `resolve_poppler_path()`: Locates `pdftoppm` binary path on Windows (`C:\Program Files\poppler-26.09.0\Library\bin`) and checks Linux defaults (`/usr/bin/`).
- **Unified Dispatcher (`extract_text_from_file`)**:
  - Directs `.pdf` files through `extract_text_from_pdf()` using `pdf2image.convert_from_path(dpi=200)` and `pytesseract.image_to_string()`.
  - Directs `.docx` files through `extract_text_from_docx()` using `python-docx` for instant native XML parsing.
  - Directs images (`.png`, `.jpg`, `.jpeg`, `.tiff`) through `extract_text_from_image()`.
  - Directs plain text (`.txt`) directly via buffered UTF-8 reading.

### 3.2 Information Extraction & Metadata Layer (`src/extraction/ner.py`)
- **Singleton SpaCy Loader**:
  - `get_nlp()` caches the SpaCy `en_core_web_sm` model in memory after the first import, preventing repeated model deserialization overhead.
- **Counterparty Isolation Logic**:
  - Inspects document preambles with regex patterns targeting phrases like `by and between [Party 1] and [Party 2]`.
  - Cross-references matches with SpaCy `ORG` and `PERSON` tags, discarding generic terms (e.g., *Agreement, Client, Provider, Vendor*).
- **Date & Duration Computation**:
  - Strips ordinal indicators (`st`, `nd`, `rd`, `th`) and parses dates across 8 common formats using `parse_date_string()`.
  - Computes exact calendar deltas in years and months between Effective and Expiration dates.

### 3.3 Legal Intelligence & Risk Scoring Layer (`src/risk_scoring/risk_score.py`)
- **Lazy-Loaded PyTorch Inference**:
  - `load_model_and_tokenizer()` initializes the 125M-parameter Legal-RoBERTa model upon the first incoming request, dynamically binding to GPU (`cuda`) if available, or falling back to CPU.
- **Dual-Phase Classification**:
  - **Phase 1 (Semantic Pattern Matcher)**: Instant regex scanning against `CUAD_KEYWORDS` for explicit clauses.
  - **Phase 2 (Transformer Forward Pass)**: Tokenizes candidate text paragraphs (`max_length=256`), executes forward pass with `torch.no_grad()`, and applies sigmoid activation:
    $$\hat{y}_k = \sigma(z_k) = \frac{1}{1 + e^{-z_k}}$$
  - Labels exceeding the confidence threshold ($\tau = 0.5$) are flagged.
- **Risk Calculation Engine**:
  - Base baseline score starts at 20.
  - Evaluates detected clauses against `CLAUSE_RISK_MAP`:
    - *Uncapped Liability*: +25 risk points (HIGH)
    - *Liquidated Damages*: +18 risk points (HIGH)
    - *Non-Compete*: +18 risk points (HIGH)
    - *Covenant Not To Sue*: +15 risk points (HIGH)
    - *Exclusivity & Non-Solicitation*: +10–12 risk points (MEDIUM)
  - Checks metadata deficiencies:
    - Notice period < 15 days: +15 points
    - Missing notice period: +10 points
    - Unidentified parties: +15 points
    - Missing governing jurisdiction: +10 points
    - Indefinite contract term: +10 points
  - Deducts points for risk-mitigating terms:
    - *Cap on Liability* present: -5 points
    - Notice period $\ge$ 30 days: -5 points
    - Clear governing law present: -5 points
  - Clamps output strictly between 5 and 95:
    $$\text{Risk Score} = \max(5, \min(95, \text{Score}))$$

### 3.4 API Gateway Layer (`api/main.py` & `api/routes/contract.py`)
- **FastAPI / Uvicorn**:
  - Handles concurrent HTTP request loops non-blockingly.
  - Mounts `CORSMiddleware` with unrestricted origins for local testing.
  - Uses Pydantic models (`TextAnalysisRequest`, `FullAnalysisResponse`, `ContractInfoModel`) for automated input validation and output schema serialization.
  - Manages temporary file lifecycle via `tempfile.mkdtemp()` and `shutil.rmtree()`.

---

## 4. Concurrency & Performance Characteristics

- **In-Memory Model Caching**: Initial load takes $\sim 20$–$30$ seconds (on cold start); subsequent inference passes execute in $\sim 50$–$150\text{ ms}$ on CUDA GPU.
- **Stateless Execution**: Multiple incoming requests can be processed concurrently by Uvicorn worker threads.
- **Memory Safety**: PyTorch inference strictly utilizes `torch.no_grad()` to prevent memory leaks from accumulated computational graphs.
