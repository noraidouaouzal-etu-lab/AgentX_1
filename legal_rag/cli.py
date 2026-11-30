"""Outil en ligne de commande pour indexer, evaluer et tester analyser_clause."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from legal_rag import analyser_clause
from legal_rag.evaluation import DEFAULT_BENCHMARK_CASES, evaluate_retrieval
from legal_rag.indexer import ChromaIndexer
from legal_rag.ingestion import ingest_directory, ingest_file
from legal_rag.research_agent import LegalResearchAgent


def cmd_index(args: argparse.Namespace) -> None:
    target = Path(args.path)
    if target.is_dir():
        chunks = ingest_directory(
            target,
            source_type=args.source_type,
            language=args.language,
            jurisdiction=args.jurisdiction,
        )
    else:
        chunks = ingest_file(
            target,
            source_type=args.source_type,
            language=args.language,
            jurisdiction=args.jurisdiction,
        )

    indexer = ChromaIndexer()
    added = indexer.index_chunks(chunks, reset=args.reset)
    print(f"Morceaux indexes : {added} (total collection : {indexer.count()})")


def cmd_demo(_args: argparse.Namespace) -> None:
    clause_test = {
        "contract_id": "contract_demo_001",
        "clause_id": "clause_demo_001",
        "title": "Resiliation pour non-paiement",
        "clause_type": "termination",
        "page": 2,
        "page_end": 2,
        "text": (
            "En cas de retard de paiement du loyer, le bailleur peut resilier "
            "immediatement le contrat sans preavis ni mise en demeure."
        ),
        "risk_level": "HIGH",
        "reason": "Resiliation immediate sans mise en demeure ni delai",
        "risk_indicators": ["unbalanced_obligation", "missing_notice_period"],
        "language": "fr",
        "jurisdiction": "unknown",
    }
    resultat = analyser_clause(clause_test)
    print(json.dumps(resultat, indent=2, ensure_ascii=False))


def cmd_eval(_args: argparse.Namespace) -> None:
    report = evaluate_retrieval(DEFAULT_BENCHMARK_CASES, LegalResearchAgent())
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="CLI du module Legal RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Ingerer et indexer un fichier ou dossier")
    p_index.add_argument("path", help="Chemin vers un fichier PDF/TXT/MD ou un dossier")
    p_index.add_argument("--source-type", default="legal_text")
    p_index.add_argument("--language", default="fr")
    p_index.add_argument("--jurisdiction", default="unknown")
    p_index.add_argument("--reset", action="store_true", help="Reinitialiser la collection")
    p_index.set_defaults(func=cmd_index)

    p_demo = sub.add_parser("demo", help="Tester analyser_clause en conditions reelles")
    p_demo.set_defaults(func=cmd_demo)

    p_eval = sub.add_parser("eval", help="Evaluer le retriever sur le jeu de test")
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()