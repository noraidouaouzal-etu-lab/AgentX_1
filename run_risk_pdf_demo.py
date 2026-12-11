
"""Manual end-to-end PDF contract review demo.

Run explicitly:
    python run_risk_pdf_demo.py
"""

from pathlib import Path

from document_analysis.pipeline import analyze_pdf_contract


def main() -> None:
    pdf_path = Path(
        r"contarcte\Specimen_contrat_de_bail_habitation.pdf"
    )

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Contract PDF not found: {pdf_path.resolve()}"
        )

    print("=" * 80)
    print("AGENTX LEGAL - MANUAL CONTRACT REVIEW")
    print("=" * 80)
    print(f"PDF: {pdf_path}")
    print("Jurisdiction: MA")
    print("Starting autonomous contract review...\n")

    result = analyze_pdf_contract(
        str(pdf_path),
        jurisdiction="MA",
    )

    contract_analysis = result.get("contract_analysis", {})
    clauses = contract_analysis.get("clauses", [])

    print(f"Number of clauses: {len(clauses)}")

    for index, clause in enumerate(clauses, start=1):
        print("\n" + "=" * 80)
        print(f"CLAUSE {index}: {clause.get('title')}")
        print("=" * 80)
        print("TEXT:", clause.get("text", "No text available"))
        print("RISK:", clause.get("risk_level"))
        print("SCORE:", clause.get("risk_score"))
        print("INDICATORS:", clause.get("risk_indicators"))
        print("REASON:", clause.get("reason"))

    print("\n" + "=" * 80)
    print("CONTRACT REVIEW FINISHED")
    print("=" * 80)


if __name__ == "__main__":
    main()
