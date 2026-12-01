from document_analysis.extraction.pdf_extractor import extract_text_from_pdf
from document_analysis.understanding.contract_analyzer import analyze_contract

from risk_detection.detectors.risk_detector import detect_contract_risks
from risk_detection.evaluation.risk_evaluator import evaluate_contract_risks
from legal_rag.pipeline import analyser_clause

def analyze_pdf_contract(
    pdf_path: str,
    jurisdiction: str = "unknown"
) -> dict:
    """
    Execute the complete contract analysis pipeline:
    PDF Extraction -> Contract Understanding ->
    Risk Detection -> Risk Evaluation.
    """

    # 1. Extract PDF text
    extraction_result = extract_text_from_pdf(pdf_path)

    if not extraction_result["full_text"].strip():
        raise ValueError(
            "The PDF contains no extractable text. OCR is required."
        )

    # 2. Understand contract structure
    contract_analysis = analyze_contract(extraction_result)
    contract_analysis["metadata"]["jurisdiction"] = jurisdiction.upper()

    contract_id = contract_analysis["metadata"]["contract_id"]

    # 3. Prepare clauses for risk detection
    clauses = [
        {
            **clause,
            "contract_id": contract_id
        }
        for clause in contract_analysis["clauses"]
    ]

    # 4. Detect potential risks
    detected_risks = detect_contract_risks(clauses)

    # 5. Evaluate detected risks
    evaluated_risks = evaluate_contract_risks(detected_risks)

    # 6. Merge risk results with original clause information
    risk_by_id = {
        risk["clause_id"]: risk
        for risk in evaluated_risks
    }

    analyzed_clauses = []

    for clause in clauses:
        risk = risk_by_id.get(clause["clause_id"], {})

        analyzed_clauses.append({
            **clause,
            "risk_indicators": risk.get("risk_indicators", []),
            "risk_level": risk.get("risk_level", "LOW"),
            "risk_score": risk.get("risk_score", 0),
            "reason": risk.get("reason", "No risk evaluation available.")
        })

        # 7. Legal RAG analysis
    jurisdiction = contract_analysis["metadata"]["jurisdiction"]
    language = contract_analysis["metadata"]["language"]

    legal_assessments = []

    for clause in analyzed_clauses:
        if jurisdiction == "UNKNOWN":
            legal_result = {
                "status": "insufficient_sources",
                "explanation": "Legal analysis skipped: contract jurisdiction is not specified.",
                "retrieved_sources": [],
                "suggested_revision": "",
                "limitations": ["Please specify the contract jurisdiction (MA, FR, etc.)."]
            }
        else:
            rag_input = {
                **clause,
                "language": language,
                "jurisdiction": jurisdiction
            }
            legal_result = analyser_clause(rag_input)

        clause["legal_analysis"] = legal_result
        legal_assessments.append({
            "clause_id": clause["clause_id"],
            **legal_result
        })

    contract_analysis["clauses"] = analyzed_clauses

    return {
        "extraction": extraction_result,
        "contract_analysis": contract_analysis,
        "risk_assessment": evaluated_risks,
        "legal_assessment": legal_assessments
    }


if __name__ == "__main__":
    pdf_path = input("Enter contract PDF path: ")

    try:
        result = analyze_pdf_contract(pdf_path)

        print("\n===== CONTRACT ANALYSIS =====")
        print("Filename:", result["extraction"]["filename"])
        print("Pages:", result["extraction"]["total_pages"])
        print("Language:", result["contract_analysis"]["metadata"]["language"])

        print("\n===== PARTIES =====")
        for party in result["contract_analysis"]["parties"]:
            print(party)

        print("\n===== RISK ASSESSMENT =====")
        for risk in result["risk_assessment"]:
            print("\nClause:", risk["title"])
            print("Risk level:", risk["risk_level"])
            print("Score:", risk["risk_score"])
            print("Indicators:", risk["risk_indicators"])
            print("Reason:", risk["reason"])

    except Exception as error:
        print("Error:", error)
