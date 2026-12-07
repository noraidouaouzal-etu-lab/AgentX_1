from types import SimpleNamespace
import pytest

from legal_rag.llm import GeminiClient, LLMError, parse_json_response


class FakeModels:
    def __init__(self, text: str) -> None:
        self._text = text
        self.last_call = None

    def generate_content(self, model: str, contents: str):
        self.last_call = (model, contents)
        return SimpleNamespace(text=self._text)


class FakeGenaiClient:
    def __init__(self, text: str) -> None:
        self.models = FakeModels(text)


def test_parse_json_response_propre():
    data = parse_json_response('{"explanation": "ok", "limitations": []}')
    assert data["explanation"] == "ok"


def test_parse_json_response_avec_balises_markdown():
    raw = '```json\n{"explanation": "ok", "suggested_revision": "nouveau texte"}\n```'
    data = parse_json_response(raw)
    assert data["suggested_revision"] == "nouveau texte"


def test_parse_json_response_invalide():
    with pytest.raises(LLMError):
        parse_json_response("ceci n'est pas du json")
    with pytest.raises(LLMError):
        parse_json_response('["liste", "pas", "objet"]')


def test_gemini_client_sans_cle_leve_erreur(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = GeminiClient(load_env=False)
    with pytest.raises(LLMError):
        client.generate("Bonjour")


def test_gemini_client_avec_client_injecte():
    fake = FakeGenaiClient('```json\n{"explanation": "clair"}\n```')
    client = GeminiClient(model="gemini-test", client=fake)
    result = client.generate_json("Analyse cette clause")
    assert result == {"explanation": "clair"}
    assert fake.models.last_call == ("gemini-test", "Analyse cette clause")


def test_gemini_client_fallback_sur_erreur_modele():
    class FlakyModels:
        def __init__(self) -> None:
            self.calls = []

        def generate_content(self, model: str, contents: str):
            self.calls.append(model)
            if model == "modele-sature":
                raise RuntimeError("503 unavailable")
            return SimpleNamespace(text="OK fallback")

    fake = SimpleNamespace(models=FlakyModels())
    client = GeminiClient(
        model="modele-sature",
        client=fake,
        fallback_models=("modele-secours",),
    )
    assert client.generate("Test") == "OK fallback"
    assert fake.models.calls == ["modele-sature", "modele-secours"]
def test_gemini_client_quota_error_arrete_fallback():
    class QuotaModels:
        def __init__(self):
            self.calls = []

        def generate_content(self, model: str, contents: str):
            self.calls.append(model)
            raise RuntimeError(
                "429 RESOURCE_EXHAUSTED: Gemini API quota exceeded"
            )

    fake = SimpleNamespace(models=QuotaModels())

    client = GeminiClient(
        model="modele-sature",
        client=fake,
        fallback_models=("modele-secours", "modele-secondaire"),
    )

    with pytest.raises(LLMError):
        client.generate("Test quota")

    # Le fallback ne doit pas être appelé après une erreur de quota.
    assert fake.models.calls == ["modele-sature"]


def test_gemini_client_reponse_vide_leve_erreur():
    fake = FakeGenaiClient("")

    client = GeminiClient(
        model="gemini-test",
        client=fake,
        fallback_models=(),
    )

    with pytest.raises(LLMError):
        client.generate("Test réponse vide")
