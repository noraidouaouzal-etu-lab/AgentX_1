"""Formats communs entre la partie de Nora et le Legal RAG de Malak."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

RISK_LEVELS = ("LOW", "MEDIUM", "HIGH")
STATUSES = ("ok", "insufficient_sources")
SOURCE_TYPES = ("legal_text", "benchmark_dataset", "unknown")
DISCLAIMER = "Cette proposition ne constitue pas un avis juridique."


class SchemaError(ValueError):
    """Donnee d'entree ou de sortie invalide."""


@dataclass
class ClauseInput:
    """Clause analysee par Nora, recue par l'agent juridique."""

    contract_id: str
    clause_id: str
    text: str
    title: str = ""
    clause_type: str = ""
    page: int | None = None
    page_end: int | None = None
    risk_level: str = ""
    reason: str = ""
    risk_indicators: list[str] = field(default_factory=list)
    language: str = "unknown"
    jurisdiction: str = "unknown"

    @classmethod
    def from_dict(cls, data: dict) -> "ClauseInput":
        if not isinstance(data, dict):
            raise SchemaError("La clause doit etre un dictionnaire.")
        for key in ("contract_id", "clause_id", "text"):
            value = data.get(key)
            if not isinstance(value, str) or not value.strip():
                raise SchemaError(f"Champ obligatoire manquant ou vide : {key}")
        risk = data.get("risk_level", "")
        if risk and risk not in RISK_LEVELS:
            raise SchemaError(f"risk_level invalide : {risk!r} (attendu : {RISK_LEVELS})")
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class RetrievedSource:
    """Un passage retrouve dans la base juridique, avec sa source."""

    source_id: str
    title: str
    location: str
    passage: str
    score: float
    source_type: str = "unknown"

    def __post_init__(self) -> None:
        if self.source_type not in SOURCE_TYPES:
            raise SchemaError(f"source_type invalide : {self.source_type!r}")


@dataclass
class ClauseAnalysis:
    """Resultat renvoye par l'agent juridique pour une clause."""

    contract_id: str
    clause_id: str
    query: str
    status: str
    retrieved_sources: list[RetrievedSource] = field(default_factory=list)
    explanation: str = ""
    suggested_revision: str = ""
    changes_explanation: str = ""
    limitations: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise SchemaError(f"status invalide : {self.status!r} (attendu : {STATUSES})")
        if self.status == "insufficient_sources":
            if self.retrieved_sources:
                raise SchemaError("insufficient_sources ne doit contenir aucune source.")
            if not self.limitations:
                raise SchemaError("insufficient_sources doit expliquer pourquoi dans limitations.")

    def to_dict(self) -> dict:
        return asdict(self)