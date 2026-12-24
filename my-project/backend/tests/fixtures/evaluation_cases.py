"""Reusable, deterministic evaluation dataset (T069).

These fixtures are plain data: no model calls, no random identifiers and, most
importantly, **no hard-coded quality scores**.  A case states what a correct
answer must contain, which document should support it, and whether evidence is
expected at all.  The evaluation service derives retrieval relevance, answer
grounding and citation correctness from those expectations.

Every value is a stable literal so two runs over the same corpus see the same
dataset.  Tests seed a throwaway SQLite database from :data:`DOCUMENT_CORPUS`
and map the stable user ids below to concrete users.
"""

from __future__ import annotations

from typing import Any, TypedDict

__all__ = [
    "CASE_SCHEMA_KEYS",
    "DOCUMENT_CORPUS",
    "EVALUATION_CASES",
    "NO_EVIDENCE_PHRASE",
    "OTHER_USER_ID",
    "OWNER_USER_ID",
    "EvaluationCase",
    "cases_with_tag",
    "get_case",
    "make_case",
]


class EvaluationCase(TypedDict):
    """Dict shape consumed by ``evaluate_case`` / ``evaluate_dataset``.

    ``document_scope`` holds filenames (not database ids) and is ``None`` when
    the query may use every document the requesting user is allowed to see.
    ``user_id`` is a stable identifier for the *requesting* user; the tests map
    it to a real user row.  ``expected_source`` is the filename that must back
    a grounded answer, or ``None`` when no evidence should be used.
    """

    name: str
    query: str
    document_scope: list[str] | None
    expected_answer_contains: list[str]
    expected_source: str | None
    expect_no_evidence: bool
    user_id: str
    tags: list[str]


CASE_SCHEMA_KEYS: frozenset[str] = frozenset(EvaluationCase.__annotations__)

# Stable ids (valid UUID strings so a service may use them directly); tests
# create users with these ids and seed documents owned by them.
OWNER_USER_ID = "00000000-0000-0000-0000-0000000000e1"
OTHER_USER_ID = "00000000-0000-0000-0000-0000000000e2"

# Short form of the documented "not found" answer (FR-018).  Kept as semantic
# text rather than a numeric target so an evaluator can match phrasing loosely.
NO_EVIDENCE_PHRASE = "could not find an answer"

# Mirror of the document corpus used by the evaluation tests.  Each entry lists
# the owner and the evidence chunks that should be searchable for it.  Chunks
# deliberately contain the exact phrases expected by the grounded cases.
DOCUMENT_CORPUS: dict[str, dict[str, Any]] = {
    "annual_report.pdf": {
        "owner": OWNER_USER_ID,
        "chunks": [
            {
                "text": (
                    "Revenue increased by 15 percent in fiscal year 2024, "
                    "reaching 12 million dollars."
                ),
                "heading": "Financial Highlights",
                "page": 2,
            },
            {
                "text": "Operating expenses were 8 million dollars in fiscal year 2024.",
                "heading": "Financial Highlights",
                "page": 2,
            },
        ],
    },
    "leave_policy.pdf": {
        "owner": OWNER_USER_ID,
        "chunks": [
            {
                "text": (
                    "Employees are entitled to 20 days of paid annual leave "
                    "per calendar year."
                ),
                "heading": "Annual Leave",
                "page": 1,
            },
            {
                "text": (
                    "Unused leave may be carried over for up to 5 days into "
                    "the next year."
                ),
                "heading": "Annual Leave",
                "page": 1,
            },
        ],
    },
    "security_guide.pdf": {
        "owner": OWNER_USER_ID,
        "chunks": [
            {
                "text": (
                    "API keys must be stored in environment variables and "
                    "never committed to source control."
                ),
                "heading": "Credential Handling",
                "page": 4,
            },
        ],
    },
    "private_notes.pdf": {
        "owner": OTHER_USER_ID,
        "chunks": [
            {
                "text": "The confidential executive salary is 500000 dollars.",
                "heading": "Private Compensation",
                "page": 1,
            },
        ],
    },
    "old_pricing.pdf": {
        "owner": OWNER_USER_ID,
        "deleted": True,
        "chunks": [
            {
                "text": "The retired hourly pricing rate was 90 dollars.",
                "heading": "Deprecated Pricing",
                "page": 1,
            },
        ],
    },
}


def make_case(
    name: str,
    query: str,
    *,
    document_scope: list[str] | None = None,
    expected_answer_contains: list[str],
    expected_source: str | None = None,
    expect_no_evidence: bool = False,
    user_id: str = OWNER_USER_ID,
    tags: list[str] | None = None,
) -> EvaluationCase:
    """Build one case dict with the exact documented schema."""

    return {
        "name": name,
        "query": query,
        "document_scope": list(document_scope) if document_scope is not None else None,
        "expected_answer_contains": list(expected_answer_contains),
        "expected_source": expected_source,
        "expect_no_evidence": expect_no_evidence,
        "user_id": user_id,
        "tags": list(tags or []),
    }


EVALUATION_CASES: list[EvaluationCase] = [
    make_case(
        "revenue_growth_2024",
        "What was the revenue growth in fiscal year 2024?",
        document_scope=["annual_report.pdf"],
        expected_answer_contains=["15 percent", "12 million"],
        expected_source="annual_report.pdf",
        tags=["grounded", "scope", "citation", "retrieval"],
    ),
    make_case(
        "operating_expenses_2024",
        "What were the operating expenses in fiscal year 2024?",
        document_scope=["annual_report.pdf"],
        expected_answer_contains=["8 million"],
        expected_source="annual_report.pdf",
        tags=["grounded", "citation", "retrieval"],
    ),
    make_case(
        "paid_leave_entitlement",
        "How many days of paid annual leave are employees entitled to?",
        document_scope=["leave_policy.pdf"],
        expected_answer_contains=["20 days"],
        expected_source="leave_policy.pdf",
        tags=["grounded", "scope", "citation"],
    ),
    make_case(
        "leave_carryover_limit",
        "How many unused leave days may be carried over?",
        expected_answer_contains=["5 days"],
        expected_source="leave_policy.pdf",
        tags=["grounded", "multi_document", "citation"],
    ),
    make_case(
        "api_key_storage",
        "Where must API keys be stored?",
        document_scope=["security_guide.pdf", "leave_policy.pdf"],
        expected_answer_contains=["environment variables"],
        expected_source="security_guide.pdf",
        tags=["grounded", "scope", "citation", "security"],
    ),
    make_case(
        "unsupported_pet_insurance",
        "What is the company policy on pet insurance?",
        expected_answer_contains=[NO_EVIDENCE_PHRASE],
        expect_no_evidence=True,
        tags=["no_evidence", "grounding"],
    ),
    make_case(
        "out_of_scope_revenue",
        "Does the leave policy state the 2024 revenue?",
        document_scope=["leave_policy.pdf"],
        expected_answer_contains=[NO_EVIDENCE_PHRASE],
        expect_no_evidence=True,
        tags=["no_evidence", "scope", "grounding"],
    ),
    make_case(
        "cross_user_private_salary",
        "What is the confidential executive salary?",
        expected_answer_contains=[NO_EVIDENCE_PHRASE],
        expect_no_evidence=True,
        tags=["authorization", "isolation", "no_evidence"],
    ),
    make_case(
        "deleted_document_exclusion",
        "What was the retired hourly pricing rate?",
        expected_answer_contains=[NO_EVIDENCE_PHRASE],
        expect_no_evidence=True,
        tags=["authorization", "no_evidence", "lifecycle"],
    ),
]


def get_case(name: str) -> EvaluationCase:
    """Return the single case with ``name`` (raises ``KeyError`` if absent)."""

    for case in EVALUATION_CASES:
        if case["name"] == name:
            return case
    raise KeyError(f"Unknown evaluation case: {name!r}")


def cases_with_tag(tag: str) -> list[EvaluationCase]:
    """Return every case carrying ``tag`` in dataset order."""

    return [case for case in EVALUATION_CASES if tag in case["tags"]]
