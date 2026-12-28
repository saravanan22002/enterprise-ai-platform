
import json
from pathlib import Path

policy_path = Path("data/documents/company_policy.txt")
output_path = Path("data/evaluation/rag_golden_dataset.json")

policy = policy_path.read_text(encoding="utf-8")

questions = [
    {
        "question": "Within how many business hours must customer support respond to queries?",
        "answer": "Within 24 business hours.",
        "supported": True,
        "context": "The customer support team must respond to customer queries within 24 business hours."
    },
    {
        "question": "When must high-priority complaints be reviewed?",
        "answer": "Within 4 business hours.",
        "supported": True,
        "context": "High-priority complaints must be reviewed within 4 business hours."
    },
    {
        "question": "Does every customer complaint need a ticket ID?",
        "answer": "Yes. Every customer complaint must have a unique ticket ID.",
        "supported": True,
        "context": "Every customer complaint must have a unique ticket ID."
    },
    {
        "question": "How many days after purchase can a customer request a refund?",
        "answer": "Within 7 calendar days of purchase.",
        "supported": True,
        "context": "Customers can request a refund within 7 calendar days of purchase."
    },
    {
        "question": "What information must a refund request include?",
        "answer": "The transaction ID and the reason for the refund.",
        "supported": True,
        "context": "Refund requests must include the transaction ID and reason."
    },
    {
        "question": "How quickly should approved refunds be processed?",
        "answer": "Within 5 business days.",
        "supported": True,
        "context": "Approved refunds should be processed within 5 business days."
    },
    {
        "question": "Which team handles duplicate payment complaints?",
        "answer": "The billing team.",
        "supported": True,
        "context": "Duplicate payment complaints must be escalated to the billing team."
    },
    {
        "question": "Must customer personal information remain confidential?",
        "answer": "Yes. Customer personal information must be kept confidential.",
        "supported": True,
        "context": "Customer personal information must be kept confidential."
    },
    {
        "question": "Can employees share customer passwords?",
        "answer": "No. Employees must never share customer passwords.",
        "supported": True,
        "context": "Employees must never share customer passwords or payment card details."
    },
    {
        "question": "Can employees share customer payment card details?",
        "answer": "No. Employees must never share payment card details.",
        "supported": True,
        "context": "Employees must never share customer passwords or payment card details."
    },
    {
        "question": "Who should have access to customer records?",
        "answer": "Only authorized employees.",
        "supported": True,
        "context": "Access to customer records must be restricted to authorized employees."
    },
    {
        "question": "How should sensitive customer information appear in reports?",
        "answer": "It must be masked.",
        "supported": True,
        "context": "Sensitive customer information must be masked in reports."
    },
    {
        "question": "What support should customers with repeated complaints receive?",
        "answer": "They should receive additional support.",
        "supported": True,
        "context": "Customers with repeated complaints should receive additional support."
    },
    {
        "question": "How often should high-risk customers be reviewed?",
        "answer": "Every week.",
        "supported": True,
        "context": "The customer success team should review high-risk customers every week."
    },
    {
        "question": "When should customer satisfaction feedback be collected?",
        "answer": "After issue resolution.",
        "supported": True,
        "context": "Customer satisfaction feedback should be collected after issue resolution."
    },
    {
        "question": "Where should unresolved technical issues be escalated?",
        "answer": "To the technical support team.",
        "supported": True,
        "context": "Unresolved technical issues must be escalated to the technical support team."
    },
    {
        "question": "Which team handles billing disputes?",
        "answer": "The finance team.",
        "supported": True,
        "context": "Billing disputes must be escalated to the finance team."
    },
    {
        "question": "Who must receive reports about critical customer complaints?",
        "answer": "The operations manager.",
        "supported": True,
        "context": "Critical customer complaints must be reported to the operations manager."
    },
    {
        "question": "What is the deadline for reviewing a high-priority complaint?",
        "answer": "Within 4 business hours.",
        "supported": True,
        "context": "High-priority complaints must be reviewed within 4 business hours."
    },
    {
        "question": "What should happen when a customer has repeated complaints?",
        "answer": "The customer should receive additional support.",
        "supported": True,
        "context": "Customers with repeated complaints should receive additional support."
    },
    {
        "question": "What is the company's annual employee bonus percentage?",
        "answer": "This information is not specified in the company policy.",
        "supported": False,
        "context": ""
    },
    {
        "question": "How many vacation days do employees receive?",
        "answer": "This information is not specified in the company policy.",
        "supported": False,
        "context": ""
    },
    {
        "question": "What is the company's office opening time?",
        "answer": "This information is not specified in the company policy.",
        "supported": False,
        "context": ""
    },
    {
        "question": "What is the minimum employee salary?",
        "answer": "This information is not specified in the company policy.",
        "supported": False,
        "context": ""
    },
    {
        "question": "Which courier company does the business use?",
        "answer": "This information is not specified in the company policy.",
        "supported": False,
        "context": ""
    }
]

dataset = {
    "dataset_name": "Enterprise Customer Support RAG Evaluation",
    "source_document": str(policy_path),
    "total_questions": len(questions),
    "supported_questions": sum(q["supported"] for q in questions),
    "unsupported_questions": sum(not q["supported"] for q in questions),
    "questions": questions
}

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(
    json.dumps(dataset, indent=4),
    encoding="utf-8"
)

print("RAG evaluation dataset created successfully!")
print("Total questions:", len(questions))
print("Supported questions:", dataset["supported_questions"])
print("Unsupported questions:", dataset["unsupported_questions"])
print("Saved to:", output_path)
