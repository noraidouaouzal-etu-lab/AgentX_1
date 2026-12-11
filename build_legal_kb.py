
from pathlib import Path
import argparse
import sys

from legal_rag.ingestion import ingest_file
from legal_rag.indexer import ChromaIndexer


def main():
    parser = argparse.ArgumentParser(
        description="Rebuild the Moroccan DOC legal knowledge base."
    )
    parser.add_argument(
        "--output",
        default="chroma_db",
        help="Output directory for the new ChromaDB database.",
    )
    args = parser.parse_args()

    pdf = Path("data/legal_kb/doc_maroc.pdf")
    output = Path(args.output)

    if not pdf.is_file():
        raise FileNotFoundError(f"Source PDF not found: {pdf}")

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}\n"
            "Choose another output directory. Existing data was not modified."
        )

    print("1. Extracting legal content...")
    chunks = ingest_file(
        pdf,
        source_type="legal_text",
        language="fr",
        jurisdiction="MA",
        title="D.O.C. Marocain officiel",
    )

    if not chunks:
        raise RuntimeError("No legal chunks were extracted.")

    print(f"Extracted chunks: {len(chunks)}")

    print("\n2. Building ChromaDB...")
    indexer = ChromaIndexer(
        chroma_dir=output,
        collection_name="legal_kb",
    )

    inserted = indexer.index_chunks(chunks)

    print("\n3. Verifying database...")
    count = indexer.count()

    if inserted != len(chunks) or count != len(chunks):
        raise RuntimeError(
            f"Verification failed: extracted={len(chunks)}, "
            f"inserted={inserted}, stored={count}"
        )

    sample = indexer._collection.get(limit=1)
    metadata = sample["metadatas"][0]

    if metadata.get("jurisdiction") != "MA":
        raise RuntimeError("Jurisdiction metadata verification failed.")

    if metadata.get("language") != "fr":
        raise RuntimeError("Language metadata verification failed.")

    print(f"Database created: {output.resolve()}")
    print(f"Documents stored: {count}")
    print(f"Jurisdiction: {metadata['jurisdiction']}")
    print(f"Language: {metadata['language']}")
    print("\nSUCCESS: Legal knowledge base built and verified.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
