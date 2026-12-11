import dataclasses

import pytest

from legal_rag.config import ConfigError, get_settings


def test_valeurs_par_defaut():
    s = get_settings({})
    assert s.top_k == 3
    assert s.min_score == 0.45
    assert s.collection_name == "legal_kb"
    assert s.chroma_dir.name == "chroma_db"
    assert s.kb_dir.parts[-2:] == ("data", "legal_kb")
    assert s.kb_dir.is_relative_to(s.project_root)


def test_modele_llm_modifiable():
    assert get_settings({"GEMINI_MODEL": "autre-modele"}).llm_model == "autre-modele"


def test_modele_embedding_modifiable():
    s = get_settings({"LEGAL_RAG_EMBEDDING_MODEL": "autre-embedding"})
    assert s.embedding_model == "autre-embedding"


def test_top_k_non_numerique():
    with pytest.raises(ConfigError):
        get_settings({"LEGAL_RAG_TOP_K": "abc"})


def test_top_k_zero_refuse():
    with pytest.raises(ConfigError):
        get_settings({"LEGAL_RAG_TOP_K": "0"})


def test_top_k_negatif_refuse():
    with pytest.raises(ConfigError):
        get_settings({"LEGAL_RAG_TOP_K": "-1"})


def test_min_score_hors_bornes():
    with pytest.raises(ConfigError):
        get_settings({"LEGAL_RAG_MIN_SCORE": "1.5"})


def test_min_score_non_numerique():
    with pytest.raises(ConfigError):
        get_settings({"LEGAL_RAG_MIN_SCORE": "abc"})


@pytest.mark.parametrize("score", ["0", "1"])
def test_min_score_limites_valides(score):
    s = get_settings({"LEGAL_RAG_MIN_SCORE": score})
    assert s.min_score == float(score)


def test_configuration_non_modifiable():
    s = get_settings({})
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.top_k = 10


def test_la_cle_api_n_apparait_jamais():
    s = get_settings({"GEMINI_API_KEY": "cle-secrete-123"})
    assert not hasattr(s, "gemini_api_key")
    assert "cle-secrete-123" not in repr(s)


def test_fournisseur_llm_par_defaut():
    s = get_settings({})
    assert s.llm_provider == "gemini"
    assert s.openrouter_model == "openrouter/free"


def test_fournisseur_openrouter_configurable():
    s = get_settings({
        "LLM_PROVIDER": "openrouter",
        "OPENROUTER_MODEL": "modele-test",
    })
    assert s.llm_provider == "openrouter"
    assert s.openrouter_model == "modele-test"


def test_fournisseur_llm_invalide():
    with pytest.raises(ConfigError):
        get_settings({"LLM_PROVIDER": "inconnu"})


def test_cle_openrouter_n_est_pas_stockee():
    s = get_settings({"OPENROUTER_API_KEY": "secret-test"})
    assert not hasattr(s, "openrouter_api_key")
    assert "secret-test" not in repr(s)