import os
from pdf2image import convert_from_path
import pytesseract

POPPLER_BIN_PATH = r"C:\Program Files\poppler-26.07.0\Library\bin"  
TESSERACT_EXE_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE_PATH

def extract_text_from_raw_pdf(pdf_path: str, dpi: int = 300) -> str:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Target PDF file not found at: {pdf_path}")
        
    print(f"Starting pipeline processing for: {os.path.basename(pdf_path)}")
    
    try:
        pages = convert_from_path(pdf_path, dpi=dpi, poppler_path=POPPLER_BIN_PATH)
    except Exception as e:
        raise RuntimeError(f"Poppler processing failed during PDF conversion: {str(e)}")
        
    extracted_document_text = []
    
    for page_number, page_image in enumerate(pages, start=1):
        print(f"OCR Processing: Page {page_number}/{len(pages)}...")
        page_text = pytesseract.image_to_string(page_image)
        extracted_document_text.append(f"--- PAGE {page_number} ---\n{page_text}")
        
    print("OCR extraction completed successfully.")
    return "\n\n".join(extracted_document_text)

if __name__ == "__main__":
    sample_contract = r"C:\Users\shashwath\Downloads\DSML PROJECT DOCUMENT.pdf"
    
    # Pre-execution Path Verification Checks
    print("--- Running Pre-flight Path Verification Checks ---")
    poppler_valid = os.path.exists(os.path.join(POPPLER_BIN_PATH, "pdftoppm.exe")) or os.path.exists(os.path.join(POPPLER_BIN_PATH, "pdftoppm"))
    tesseract_valid = os.path.exists(TESSERACT_EXE_PATH)
    pdf_valid = os.path.exists(sample_contract)
    
    print(f"1. Poppler Binary folder valid? -> {poppler_valid} (Path: {POPPLER_BIN_PATH})")
    print(f"2. Tesseract Executable valid? -> {tesseract_valid} (Path: {TESSERACT_EXE_PATH})")
    print(f"3. Target PDF Document valid?  -> {pdf_valid} (Path: {sample_contract})")
    print("---------------------------------------------------\n")

    if not poppler_valid:
        print("Error: Your POPPLER_BIN_PATH folder path does not exist or is missing 'pdftoppm.exe'. Check Step 1.")
    elif not tesseract_valid:
        print("Error: TESSERACT_EXE_PATH configuration is invalid. Verify your installation path.")
    elif not pdf_valid:
        print("Error: Cannot find 'DSML PROJECT DOCUMENT.pdf' in your Downloads directory.")
    else:
        print("All paths verified. Starting pipeline execution...")
        try:
            text_output = extract_text_from_raw_pdf(sample_contract)
            print("\n--- SAMPLE OUTPUT (FIRST 500 CHARACTERS) ---")
            print(text_output[:500])
        except Exception as error:
            print(f"\nExecution Failure: {error}")