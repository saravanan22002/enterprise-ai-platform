
from src.enrich_ticket_labels import (
    classify_priority,
    classify_intent,
    extract_entities
)


def test_high_priority_ticket():
    assert classify_priority(
        "Please resolve this immediately"
    ) == "High"


def test_low_priority_ticket():
    assert classify_priority(
        "Thank you for your support"
    ) == "Low"


def test_billing_intent():
    assert classify_intent(
        "I need a refund for my payment"
    ) == "Billing Request"


def test_delivery_intent():
    assert classify_intent(
        "My package has not arrived"
    ) == "Delivery Request"


def test_technical_intent():
    assert classify_intent(
        "The application crashes during login"
    ) == "Technical Support"


def test_person_entity():
    result = extract_entities(
        "John Smith requested help"
    )
    assert "John Smith" in result["person_names"]


def test_date_entity():
    result = extract_entities(
        "The payment is due on December 20, 2026"
    )
    assert "December 20, 2026" in result["dates"]


def test_money_entity():
    result = extract_entities(
        "I paid Rs. 2500"
    )
    assert "Rs. 2500" in result["monetary_amounts"]


def test_organization_entity():
    result = extract_entities(
        "Acme Technologies contacted our support team"
    )
    assert "Acme Technologies" in result["organizations"]
