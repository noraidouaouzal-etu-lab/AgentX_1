import pymupdf
import pytest

from legal_rag.ingestion import (
    LegalChunk,
    chunk_legal_text,
    ingest_directory,
    ingest_file,
)


def test_legal_chunk_validation():
    with pytest.raises(ValueError):
        LegalChunk(
            chunk_id="c1",
            source_id="s1",
            title="Titre",
            location="Article 1",
            text="   ",
        )
    with pytest.raises(ValueError):
        LegalChunk(
            chunk_id="c1",
            source_id="s1",
            title="Titre",
            location="Article 1",
            text="Contenu valide de test.",
            source_type="invalide",
        )


def test_decoupage_articles_francais():
    texte = (
        "Article 1 : Le present contrat est conclu pour trois ans.\n"
        "Article 2 : Le locataire paie le loyer avant le cinq du mois."
    )
    chunks = chunk_legal_text(
        texte,
        source_id="bail",
        title="Loi sur le bail",
        source_type="legal_text",
        language="fr",
        jurisdiction="MA",
        page=1,
    )
    assert len(chunks) == 2
    assert chunks[0].location == "Article 1"
    assert chunks[1].location == "Article 2"
    assert chunks[0].source_type == "legal_text"
    assert chunks[0].language == "fr"
    assert chunks[0].jurisdiction == "MA"


def test_decoupage_sections_anglais():
    texte = (
        "Section 1.1: Either party may terminate with 30 days written notice.\n"
        "Section 1.2: Liability shall be limited to direct damages only."
    )
    chunks = chunk_legal_text(
        texte,
        source_id="msa",
        title="Master Services Agreement",
        source_type="benchmark_dataset",
        language="en",
    )
    assert len(chunks) == 2
    assert chunks[0].location == "Section 1.1"
    assert chunks[1].location == "Section 1.2"


def test_decoupage_texte_long_avec_overlap():
    texte = " ".join(["mot"] * 120)
    chunks = chunk_legal_text(
        texte,
        source_id="long",
        title="Longue clause",
        max_chars=120,
        overlap=30,
    )
    assert len(chunks) > 2
    assert all(len(c.text) <= 120 for c in chunks)


def test_ingest_file_txt_et_pdf(tmp_path):
    txt_file = tmp_path / "code_test.txt"
    txt_file.write_text(
        "Article 10 : Toute clause abusive est reputee non ecrite.",
        encoding="utf-8",
    )
    txt_chunks = ingest_file(txt_file, source_type="legal_text", language="fr")
    assert len(txt_chunks) == 1
    assert txt_chunks[0].location == "Article 10"

    pdf_file = tmp_path / "contrat_test.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(50, 50, 545, 790),
        "Clause 1 : Confidentialite stricte entre les deux parties.",
        fontsize=12,
        fontname="helv",
    )
    doc.save(pdf_file)
    doc.close()

    pdf_chunks = ingest_file(pdf_file, source_type="benchmark_dataset", language="fr")
    assert len(pdf_chunks) == 1
    assert pdf_chunks[0].page == 1
    assert pdf_chunks[0].location == "Clause 1"


def test_ingest_directory_ignore_fichiers_non_supportes(tmp_path):
    (tmp_path / "doc.txt").write_text(
        "Article 1 : Disposition generale applicable aux contrats.", encoding="utf-8"
    )
    (tmp_path / "notes.json").write_text('{"ignore": true}', encoding="utf-8")

    chunks = ingest_directory(tmp_path, source_type="legal_text")
    assert len(chunks) == 1
    assert chunks[0].source_id == "doc"


def test_ingest_fichier_inexistant(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_file(tmp_path / "absent.pdf")
def test_article_premier_is_recognized():
    texte = (
        "Article Premier : Les obligations dérivent "
        "des conventions et autres faits juridiques.\n"
        "Article 2 : Les obligations sont régies par la loi."
    )

    chunks = chunk_legal_text(
        texte,
        source_id="doc_maroc",
        title="Code des obligations et des contrats",
        source_type="legal_text",
        language="fr",
        jurisdiction="MA",
        page=1,
    )

    assert chunks[0].location == "Article Premier"
    assert chunks[1].location == "Article 2"


def test_articles_with_hyphenated_numbers_are_distinguished():
    texte = (
        "Article 618 : Disposition générale sur la vente.\n"
        "Article 618-1 : Définition de la vente en état futur "
        "d'achèvement.\n"
        "Article 618-20 : Transfert de propriété."
    )

    chunks = chunk_legal_text(
        texte,
        source_id="doc_maroc",
        title="Code des obligations et des contrats",
        source_type="legal_text",
        language="fr",
        jurisdiction="MA",
        page=83,
    )

    assert len(chunks) == 3
    assert [chunk.location for chunk in chunks] == [
        "Article 618",
        "Article 618-1",
        "Article 618-20",
    ]


def test_article_continuation_across_pdf_pages_keeps_article_number(tmp_path):
    pdf_file = tmp_path / "article_continuation.pdf"

    doc = pymupdf.open()

    page1 = doc.new_page()
    page1.insert_text(
        (50, 70),
        "Article 6 : L'obligation peut être attaquée par le tuteur.",
    )

    page2 = doc.new_page()
    page2.insert_text(
        (50, 70),
        "Le mineur demeure obligé, toutefois, à concurrence du profit "
        "qu'il a retiré de l'obligation.",
    )

    doc.save(pdf_file)
    doc.close()

    chunks = ingest_file(
        pdf_file,
        source_type="legal_text",
        language="fr",
        jurisdiction="MA",
    )

    continuation = [
        chunk for chunk in chunks
        if "Le mineur demeure obligé" in chunk.text
    ]

    assert len(continuation) == 1
    assert continuation[0].location == "Article 6"
    assert continuation[0].page == 2