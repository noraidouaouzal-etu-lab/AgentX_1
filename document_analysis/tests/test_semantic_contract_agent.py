
import pytest

from legal_rag.llm import LLMError
from document_analysis.understanding.semantic_contract_agent import (
    SemanticContractAgent,
)


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, prompt):
        raise AssertionError("generate() should not be called")

    def generate_json(self, prompt):
        self.calls.append(prompt)
        return self.response


def make_analysis(
    clause_id="C1",
    evidence="Le prestataire doit payer 10 000 MAD.",
):
    return {
        "clause_id": clause_id,
        "meaning": "Le prestataire est tenu de payer.",
        "rights": [
            {
                "holder": "Le client",
                "description": "Recevoir le paiement.",
                "evidence": evidence,
            }
        ],
        "obligations": [
            {
                "responsible_party": "Le prestataire",
                "description": "Effectuer le paiement.",
                "evidence": evidence,
            }
        ],
        "conditions": [],
        "exceptions": [],
        "deadlines": [],
        "amounts": [
            {
                "description": "Montant de 10 000 MAD.",
                "evidence": evidence,
            }
        ],
        "procedures": [],
        "confidence": 0.95,
        "human_review_required": False,
        "limitations": [],
    }


def make_clause(clause_id="C1"):
    return {
        "clause_id": clause_id,
        "title": "Paiement",
        "clause_type": "payment",
        "text": "Le prestataire doit payer 10 000 MAD.",
    }


def test_valid_semantic_analysis():
    llm = FakeLLM({
        "analyses": [make_analysis()]
    })

    agent = SemanticContractAgent(llm_client=llm)

    result = agent.analyze_batch([make_clause()])

    assert len(result) == 1
    assert result[0]["clause_id"] == "C1"
    assert result[0]["meaning"]
    assert result[0]["confidence"] == 0.95
    assert result[0]["human_review_required"] is False
    assert result[0]["obligations"][0]["responsible_party"] == (
        "Le prestataire"
    )
    assert len(llm.calls) == 1


def test_ungrounded_evidence_is_removed_and_requires_review():
    llm = FakeLLM({
        "analyses": [
            make_analysis(
                evidence="Le paiement doit être effectué sous 30 jours."
            )
        ]
    })

    agent = SemanticContractAgent(llm_client=llm)

    result = agent.analyze_batch([make_clause()])

    assert result[0]["rights"] == []
    assert result[0]["obligations"] == []
    assert result[0]["amounts"] == []
    assert result[0]["human_review_required"] is True
    assert any(
        "Ungrounded evidence" in limitation
        for limitation in result[0]["limitations"]
    )


def test_missing_clause_id_in_response_raises_error():
    llm = FakeLLM({
        "analyses": []
    })

    agent = SemanticContractAgent(llm_client=llm)

    with pytest.raises(LLMError):
        agent.analyze_batch([make_clause()])


def test_duplicate_clause_ids_in_input_are_rejected():
    llm = FakeLLM({"analyses": []})

    agent = SemanticContractAgent(llm_client=llm)

    with pytest.raises(ValueError, match="Duplicate clause IDs"):
        agent.analyze_batch([
            make_clause("C1"),
            make_clause("C1"),
        ])

    assert llm.calls == []


def test_batching_splits_contract_into_multiple_calls():
    clauses = [
        make_clause("C1"),
        make_clause("C2"),
        make_clause("C3"),
    ]

    llm = FakeLLM({
        "analyses": [
            make_analysis("C1"),
            make_analysis("C2"),
        ]
    })

    agent = SemanticContractAgent(
        llm_client=llm,
        batch_size=2,
    )

    # The fake response is adapted for each batch.
    responses = [
        {"analyses": [make_analysis("C1"), make_analysis("C2")]},
        {"analyses": [make_analysis("C3")]},
    ]

    class SequentialFakeLLM:
        def __init__(self, responses):
            self.responses = responses
            self.calls = []

        def generate(self, prompt):
            raise AssertionError("generate() should not be called")

        def generate_json(self, prompt):
            self.calls.append(prompt)
            return self.responses[len(self.calls) - 1]

    sequential_llm = SequentialFakeLLM(responses)

    agent = SemanticContractAgent(
        llm_client=sequential_llm,
        batch_size=2,
    )

    result = agent.analyze_contract(clauses)

    assert len(result) == 3
    assert [item["clause_id"] for item in result] == [
        "C1",
        "C2",
        "C3",
    ]
    assert len(sequential_llm.calls) == 2


def test_empty_contract_returns_empty_list():
    llm = FakeLLM({"analyses": []})

    agent = SemanticContractAgent(llm_client=llm)

    assert agent.analyze_contract([]) == []
    assert llm.calls == []


def test_invalid_batch_size_is_rejected():
    with pytest.raises(ValueError):
        SemanticContractAgent(
            llm_client=FakeLLM({"analyses": []}),
            batch_size=0,
        )
