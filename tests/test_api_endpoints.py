import os
import sys
import io
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health_endpoint():
    print("\n[TEST 1] Testing GET /health...")
    response = client.get("/health")
    assert response.status_code == 200, f"Expected 200, got {response.status_code}"
    data = response.json()
    assert data["status"] == "healthy"
    assert "components" in data
    assert "ocr" in data["components"]
    assert "spacy_ner" in data["components"]
    assert "clause_classifier" in data["components"]
    print("  --> PASS: Health check returns 200 OK and healthy components.")


def test_root_and_dashboard():
    print("\n[TEST 2] Testing GET / and GET /dashboard...")
    # JSON request to root
    res_json = client.get("/", headers={"Accept": "application/json"})
    assert res_json.status_code == 200
    assert res_json.json()["status"] == "online"

    # HTML request to dashboard
    res_html = client.get("/dashboard")
    assert res_html.status_code == 200
    assert "Zaalima" in res_html.text
    print("  --> PASS: Root and Dashboard serve expected API metadata and HTML.")


def test_sample_contract_endpoint():
    print("\n[TEST 3] Testing GET /contract/sample...")
    response = client.get("/contract/sample")
    assert response.status_code == 200
    data = response.json()
    assert "sample_text" in data
    assert len(data["sample_text"]) > 200
    print(f"  --> PASS: Sample contract returned ({len(data['sample_text'])} chars).")


def test_analyze_text_endpoint():
    print("\n[TEST 4] Testing POST /contract/analyze-text...")
    payload = {
        "text": (
            "This Agreement is entered into on January 15, 2026, by and between "
            "ABC Technologies Pvt Ltd (\"Client\") and XYZ Solutions Ltd (\"Provider\"). "
            "Provider agrees to provide cloud infrastructure services to Client. "
            "The contract value is $50,000 and valid until December 31, 2027. "
            "Either party may terminate this agreement for convenience by providing thirty days written notice. "
            "In no event shall either party's aggregate liability exceed the total fees paid. "
            "This agreement shall be governed by the laws of California."
        )
    }
    response = client.post("/contract/analyze-text", json=payload)
    assert response.status_code == 200, f"Error: {response.text}"
    data = response.json()

    assert data["status"] == "success"
    assert data["contract_information"]["party_1"] == "ABC Technologies Pvt Ltd"
    assert data["contract_information"]["party_2"] == "XYZ Solutions Ltd"
    assert data["contract_information"]["contract_value"] == "$50,000"
    assert data["contract_information"]["jurisdiction"] == "California"
    assert "risk_analysis" in data
    assert data["risk_analysis"]["risk_score"] >= 0
    assert "clauses" in data
    assert "entities" in data
    print(f"  --> PASS: Analyze text returned valid schema. Risk Score: {data['risk_analysis']['risk_score']}/100 ({data['risk_analysis']['risk_level']}). Clauses detected: {len(data['clauses'])}.")


def test_standalone_ner_endpoint():
    print("\n[TEST 5] Testing POST /contract/ner...")
    payload = {
        "text": "This Agreement is made on March 1, 2026, between Alpha Corp and Beta LLC. Value is $100,000."
    }
    response = client.post("/contract/ner", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["entities_count"] > 0
    print(f"  --> PASS: Standalone NER returned {data['entities_count']} entities.")


def test_standalone_risk_endpoint():
    print("\n[TEST 6] Testing POST /contract/risk on high-risk text...")
    payload = {
        "text": (
            "Provider agrees to uncapped liability under this agreement. "
            "Provider shall not compete in any market for 10 years. "
            "Liquidated damages of $5,000,000 apply immediately. "
            "Client may terminate with 3 days notice."
        )
    }
    response = client.post("/contract/risk", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["risk_analysis"]["risk_level"] == "High"
    assert data["risk_analysis"]["risk_score"] > 60
    print(f"  --> PASS: Standalone Risk flagged High Risk correctly (Score: {data['risk_analysis']['risk_score']}/100).")


def test_file_upload_analysis():
    print("\n[TEST 7] Testing POST /contract/analyze with uploaded file...")
    sample_text = (
        "CONSULTING AGREEMENT\n\n"
        "This Agreement is entered into on February 10, 2026, by and between "
        "Global Enterprise Inc (\"Company\") and Expert Consulting LLC (\"Consultant\").\n"
        "Total contract value is $75,000. Valid until February 10, 2027.\n"
        "Either party may terminate this agreement by giving 30 days written notice.\n"
        "Governed by the laws of New York."
    )
    file_bytes = io.BytesIO(sample_text.encode("utf-8"))
    files = {"file": ("test_contract.txt", file_bytes, "text/plain")}

    response = client.post("/contract/analyze", files=files)
    assert response.status_code == 200, f"Error: {response.text}"
    data = response.json()
    assert data["status"] == "success"
    assert data["contract_information"]["party_1"] == "Global Enterprise Inc"
    assert data["contract_information"]["party_2"] == "Expert Consulting LLC"
    assert data["contract_information"]["contract_value"] == "$75,000"
    print(f"  --> PASS: File upload analysis successful. Method: {data['extraction_method']}.")


if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING ZAALIMA CONTRACT INTELLIGENCE API TEST SUITE")
    print("=" * 60)

    test_health_endpoint()
    test_root_and_dashboard()
    test_sample_contract_endpoint()
    test_analyze_text_endpoint()
    test_standalone_ner_endpoint()
    test_standalone_risk_endpoint()
    test_file_upload_analysis()

    print("\n" + "=" * 60)
    print("ALL 7 API TESTS COMPLETED AND PASSED SUCCESSFULLY!")
    print("=" * 60)
