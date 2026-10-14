import os
import shutil
from pathlib import Path
from typing import Optional, Dict, Any

from pdf2image import convert_from_path
import pytesseract
from PIL import Image

try:
    import docx
except ImportError:
    docx = None


# ============================================================
# DYNAMIC CONFIGURATION & PATH RESOLUTION
# ============================================================

def resolve_tesseract_path() -> Optional[str]:
    """Find tesseract executable across Windows, Linux, Docker, or system PATH."""
    env_path = os.environ.get("TESSERACT_PATH")
    if env_path and os.path.exists(env_path):
        return env_path

    # Check system PATH
    path_exec = shutil.which("tesseract")
    if path_exec:
        return path_exec

    # Common Windows paths
    windows_candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe")
    ]
    for p in windows_candidates:
        if os.path.exists(p):
            return p

    # Common Linux / Docker paths
    linux_candidates = [
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract"
    ]
    for p in linux_candidates:
        if os.path.exists(p):
            return p

    return None


def resolve_poppler_path() -> Optional[str]:
    """Find poppler bin directory across Windows, Linux, Docker, or system PATH."""
    env_path = os.environ.get("POPPLER_PATH")
    if env_path and os.path.exists(env_path):
        return env_path

    # If pdftoppm is in system PATH (standard in Linux/Docker), poppler_path can be None
    if shutil.which("pdftoppm"):
        return None

    # Common Windows paths
    windows_candidates = [
        r"C:\Program Files\poppler-26.09.0\Library\bin",
        r"C:\Program Files\poppler\Library\bin",
        r"C:\Program Files\poppler\bin",
        r"C:\poppler\Library\bin",
        r"C:\poppler\bin"
    ]
    for p in windows_candidates:
        if os.path.exists(os.path.join(p, "pdftoppm.exe")):
            return p

    # Common Linux paths
    linux_candidates = [
        "/usr/bin",
        "/usr/local/bin"
    ]
    for p in linux_candidates:
        if os.path.exists(os.path.join(p, "pdftoppm")):
            return p

    return None


# Configure default paths
TESSERACT_EXE_PATH = resolve_tesseract_path() or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
POPPLER_BIN_PATH = resolve_poppler_path() or r"C:\Program Files\poppler-26.09.0\Library\bin"

if TESSERACT_EXE_PATH and os.path.exists(TESSERACT_EXE_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE_PATH


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INPUT_PDF = DATA_PROCESSED_DIR / "sample_contract.pdf"
OUTPUT_TEXT = DATA_PROCESSED_DIR / "sample_contract.txt"


# ============================================================
# CORE EXTRACTION FUNCTIONS
# ============================================================

def is_ocr_available() -> Dict[str, Any]:
    """Check if Tesseract and Poppler are available."""
    tesseract_ok = bool(TESSERACT_EXE_PATH and os.path.exists(TESSERACT_EXE_PATH))
    if not tesseract_ok:
        tesseract_ok = bool(shutil.which("tesseract"))

    poppler_ok = bool(shutil.which("pdftoppm"))
    if not poppler_ok and POPPLER_BIN_PATH:
        poppler_ok = os.path.exists(os.path.join(POPPLER_BIN_PATH, "pdftoppm.exe")) or \
                     os.path.exists(os.path.join(POPPLER_BIN_PATH, "pdftoppm"))

    return {
        "available": tesseract_ok and poppler_ok,
        "tesseract": tesseract_ok,
        "tesseract_path": TESSERACT_EXE_PATH,
        "poppler": poppler_ok,
        "poppler_path": POPPLER_BIN_PATH
    }


def extract_text_from_pdf(pdf_path: str, dpi: int = 200) -> str:
    """Extract text from a PDF file using OCR (Poppler + Tesseract)."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    print(f"\nStarting OCR processing...")
    print(f"PDF: {pdf_path}")

    poppler_dir = resolve_poppler_path()

    try:
        if poppler_dir:
            pages = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_dir)
        else:
            pages = convert_from_path(pdf_path, dpi=dpi)
    except Exception as e:
        raise RuntimeError(f"Poppler PDF conversion failed: {e}")

    extracted_text = []
    total_pages = len(pages)

    for page_number, page_image in enumerate(pages, start=1):
        print(f"OCR Processing: Page {page_number}/{total_pages}")
        page_text = pytesseract.image_to_string(page_image)
        extracted_text.append(f"--- PAGE {page_number} ---\n{page_text.strip()}")

    print("\nOCR extraction completed successfully.")
    return "\n\n".join(extracted_text)


def extract_text_from_docx(docx_path: str) -> str:
    """Extract text from DOCX files using python-docx."""
    if not os.path.exists(docx_path):
        raise FileNotFoundError(f"DOCX file not found: {docx_path}")

    if docx is None:
        raise ImportError("python-docx is not installed.")

    doc = docx.Document(docx_path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]

    # Also extract any table cell texts
    table_texts = []
    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                table_texts.append(" | ".join(row_cells))

    full_text = "\n\n".join(paragraphs)
    if table_texts:
        full_text += "\n\n--- TABLES ---\n" + "\n".join(table_texts)

    return full_text


def extract_text_from_image(image_path: str) -> str:
    """Extract text from an image file (PNG, JPG, TIFF) using Tesseract."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    img = Image.open(image_path)
    return pytesseract.image_to_string(img).strip()


def extract_text_from_file(file_path: str, original_filename: Optional[str] = None) -> Dict[str, Any]:
    """
    Unified extraction function that handles PDF, DOCX, TXT, and Images.
    Returns dictionary with text, page/element count, method used, and status.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    filename = (original_filename or os.path.basename(file_path)).lower()
    ext = os.path.splitext(filename)[1]

    if ext == ".pdf":
        text = extract_text_from_pdf(file_path)
        pages = text.count("--- PAGE ")
        return {
            "text": text,
            "filename": original_filename or os.path.basename(file_path),
            "page_count": max(1, pages),
            "method": "OCR (Tesseract + Poppler)"
        }

    elif ext == ".docx":
        text = extract_text_from_docx(file_path)
        return {
            "text": text,
            "filename": original_filename or os.path.basename(file_path),
            "page_count": 1,
            "method": "DOCX Parser"
        }

    elif ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
        text = extract_text_from_image(file_path)
        return {
            "text": text,
            "filename": original_filename or os.path.basename(file_path),
            "page_count": 1,
            "method": "Image OCR (Tesseract)"
        }

    elif ext in [".txt", ".json", ".csv"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        return {
            "text": text,
            "filename": original_filename or os.path.basename(file_path),
            "page_count": 1,
            "method": "Plain Text Reader"
        }

    else:
        # Attempt plain text read as fallback
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            return {
                "text": text,
                "filename": original_filename or os.path.basename(file_path),
                "page_count": 1,
                "method": "Fallback Text Reader"
            }
        except Exception as e:
            raise ValueError(f"Unsupported file format: {ext} ({e})")


# ============================================================
# CLI ENTRY POINT (Preserved)
# ============================================================

if __name__ == "__main__":
    print("\n==========================================")
    print("             OCR PIPELINE")
    print("==========================================")

    ocr_status = is_ocr_available()
    print(f"Tesseract available: {ocr_status['tesseract']} ({ocr_status['tesseract_path']})")
    print(f"Poppler available:   {ocr_status['poppler']} ({ocr_status['poppler_path']})")

    if not INPUT_PDF.exists():
        print(f"\nSample PDF not found at {INPUT_PDF}. (Ready for API / user requests)")
    else:
        text = extract_text_from_pdf(str(INPUT_PDF))
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        with open(OUTPUT_TEXT, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"\nOCR extraction successful! Saved to {OUTPUT_TEXT}")