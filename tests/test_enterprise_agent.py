
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

import enterprise_agent


def test_valid_ticket_classification():

    result = enterprise_agent.run_agent(
        "classify_ticket",
        "I was charged twice and need a refund."
    )

    assert result["status"] == "success"
    assert result["tool"] == "classify_ticket"
    assert result["result"]["category"] == "Billing"
    assert result["result"]["sentiment"] in [
        "Negative",
        "Neutral",
        "Positive"
    ]



def test_empty_ticket_rejected():

    result = enterprise_agent.run_agent(
        "classify_ticket",
        ""
    )

    assert result["status"] == "error"
    assert result["message"] == "Ticket text is required."



def test_policy_search():

    with patch.object(
        enterprise_agent,
        "search_policy",
        return_value="Refunds are available within 7 calendar days."
    ):

        result = enterprise_agent.run_agent(
            "search_policy",
            "What is the refund policy?"
        )

    assert result["status"] == "success"
    assert "7 calendar days" in result["result"]


def test_unauthorized_tool_blocked():

    result = enterprise_agent.run_agent(
        "delete_database"
    )

    assert result["status"] == "blocked"
    assert result["message"] == "Tool is not allowed."


def test_invalid_tool_blocked():

    result = enterprise_agent.run_agent(
        "send_money"
    )

    assert result["status"] == "blocked"


def test_document_analysis():

    with patch.object(
        enterprise_agent,
        "analyze_company_document",
        return_value=[
            {
                "filename": "company_policy.txt",
                "analysis": "Company policy summary"
            }
        ]
    ):

        result = enterprise_agent.run_agent(
            "analyze_document"
        )

    assert result["status"] == "success"
    assert result["tool"] == "analyze_document"
    assert result["result"][0]["filename"] == "company_policy.txt"
