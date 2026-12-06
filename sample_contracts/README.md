# Sample Contracts Prepared for Analysis

This directory contains ready-to-upload contract documents across **all supported file formats** (`.pdf`, `.docx`, `.png`, `.txt`, and `.json`) and **all risk levels** (Low, Medium, and High) for testing the **Zaalima Contract Intelligence** platform.

---

## Prepared Documents Overview

| File | Format | Contract Type | Expected Risk Tier | Key Entities & Clauses Tested |
| :--- | :--- | :--- | :--- | :--- |
| `01_low_risk_msa.pdf` | Scanned-style PDF | Master Services Agreement | **Low** | Parties: *Apex Cloud Systems Pvt Ltd* & *Orion Retail Enterprises Ltd*; Value: `$120,000`; Term: `Jan 15, 2026 – Dec 31, 2027`; Notice: `60 days`; Governing Law: `California`; `Cap On Liability`, `Warranty Duration` |
| `01_low_risk_msa.txt` | Plain Text | Master Services Agreement | **Low** | Identical text baseline for fast non-OCR parsing comparison |
| `02_medium_risk_saas_agreement.docx` | Microsoft Word | Enterprise SaaS Agreement | **Medium** | Parties: *Nexus Data Analytics Inc.* & *Meridian Healthcare Solutions LLC*; Value: `$350,000`; Notice: `30 days`; `Exclusivity`, `IP Ownership Assignment`, `No-Solicit Of Employees`, `Termination For Convenience`, `Change Of Control`, `Audit Rights` |
| `03_high_risk_vendor_contract.pdf` | Scanned-style PDF | Strategic Supply & Vendor Agreement | **High** | Parties: *Vanguard Global Logistics Corp* & *Zenith Manufacturing Group*; Value: `$2,500,000`; Short Notice: `7 days`; Missing Governing Law & Expiration Date; `Uncapped Liability`, `Liquidated Damages`, `Non-Compete`, `No-Solicit Of Customers`, `Most Favored Nation`, `Price Restrictions`, `Covenant Not To Sue` |
| `03_high_risk_vendor_contract.txt` | Plain Text | Strategic Supply & Vendor Agreement | **High** | Plain-text version of the high-risk agreement for rapid text endpoint testing |
| `04_scanned_nda_contract.png` | Image (200 DPI PNG) | Mutual Non-Disclosure Agreement | **Low / Medium** | Parties: *Quantum FinTech Labs* & *Silverline Capital Partners*; Value: `$750,000`; Jurisdiction: `Delaware`; `Joint IP Ownership`, `Cap On Liability` |
| `05_api_text_payload.json` | JSON Payload | Master Services Agreement | **Low** | Ready-to-send request body for `POST /contract/analyze-text` |

---

## How to Analyze These Documents

### Option 1: Web Dashboard
1. Start the FastAPI server from the repository root (`C:\Zaalima\ContractIntelligence`):
   ```powershell
   uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
   ```
2. Open `http://127.0.0.1:8000/` in your browser.
3. Upload any file from `sample_contracts/` (`01_low_risk_msa.pdf`, `02_medium_risk_saas_agreement.docx`, `03_high_risk_vendor_contract.pdf`, or `04_scanned_nda_contract.png`) and click **Analyze**.

> **Branch Note:** The currently checked-out `main` branch only supports PDF uploads via `POST /api/analyze`. Full multi-format support (`.pdf`, `.docx`, `.png`, `.txt`), Legal-RoBERTa 41-clause classification, and the classical dashboard live on the `Manimegalai-Final` branch.

### Option 2: cURL / API Testing
**Upload a PDF to `main` branch endpoint (`POST /api/analyze`):**
```bash
curl -X POST "http://127.0.0.1:8000/api/analyze" -F "file=@sample_contracts/01_low_risk_msa.pdf"
```

**Upload any supported file on `Manimegalai-Final` (`POST /contract/analyze`):**
```bash
curl -X POST "http://127.0.0.1:8000/contract/analyze" -F "file=@sample_contracts/03_high_risk_vendor_contract.pdf"
```

**Send raw text JSON on `Manimegalai-Final` (`POST /contract/analyze-text`):**
```bash
curl -X POST "http://127.0.0.1:8000/contract/analyze-text" \
  -H "Content-Type: application/json" \
  -d @sample_contracts/05_api_text_payload.json
```
