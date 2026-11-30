
from typing import Optional, Literal, TypedDict


RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]


class ContractParty(TypedDict):
    name: Optional[str]
    role: Optional[str]


class ContractMetadata(TypedDict):
    contract_id: str
    filename: str
    language: str
    jurisdiction: str
    total_pages: int


class ContractDate(TypedDict):
    date_type: str
    value: Optional[str]
    page: Optional[int]


class ContractAmount(TypedDict):
    amount: str
    currency: Optional[str]
    context: str
    page: int


class ContractClause(TypedDict):
    clause_id: str
    title: str
    clause_type: str
    text: str
    page: int
    page_end: int
    risk_level: RiskLevel
    reason: str
    risk_indicators: list[str]


class ContractAnalysis(TypedDict):
    metadata: ContractMetadata
    parties: list[ContractParty]
    dates: list[ContractDate]
    amounts: list[ContractAmount]
    obligations: list[str]
    clauses: list[ContractClause]
