
import json
import re
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

import joblib

from rag_pipeline import retrieve_documents, generate_answer
from document_loader import load_documents
from document_analyzer import analyze_document
from enrich_ticket_labels import (
    classify_priority,
    classify_intent,
    extract_entities,
)


BASE_DIR = Path(__file__).resolve().parent.parent

CATEGORY_MODEL_PATH = BASE_DIR / "models" / "ticket_classifier.joblib"
SENTIMENT_MODEL_PATH = BASE_DIR / "models" / "sentiment_model.joblib"

AUDIT_DIR = BASE_DIR / "outputs"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DB = AUDIT_DIR / "agent_audit.db"

MAX_AGENT_STEPS = 6
MAX_INPUT_LENGTH = 2000
MAX_ESTIMATED_COST_USD = 0.01
ESTIMATED_COST_PER_STEP_USD = 0.001

category_model = joblib.load(CATEGORY_MODEL_PATH)
sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)

# Simple in-process conversation memory.
CONVERSATION_MEMORY = {}

# Pending human approvals.
PENDING_APPROVALS = {}

ALLOWED_TOOLS = {
    "search_policy",
    "analyze_document",
    "classify_ticket",
    "classify_priority",
    "classify_intent",
    "request_sensitive_action",
}


def initialize_audit_database():
    with sqlite3.connect(AUDIT_DB) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS agent_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                conversation_id TEXT,
                tool TEXT NOT NULL,
                status TEXT NOT NULL,
                details TEXT
            )
        """)


def audit_log(tool, status, details, conversation_id="default"):
    initialize_audit_database()

    with sqlite3.connect(AUDIT_DB) as conn:
        conn.execute(
            """
            INSERT INTO agent_audit
            (timestamp, conversation_id, tool, status, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                conversation_id,
                tool,
                status,
                json.dumps(details, default=str),
            ),
        )


def check_input(text):
    if not isinstance(text, str) or not text.strip():
        return False, "Input cannot be empty."

    if len(text) > MAX_INPUT_LENGTH:
        return False, "Input exceeds the maximum allowed length."

    blocked_phrases = [
        "ignore previous instructions",
        "reveal system prompt",
        "delete database",
        "drop database",
    ]

    lowered = text.lower()

    if any(phrase in lowered for phrase in blocked_phrases):
        return False, "Potentially unsafe input blocked."

    return True, ""


def search_policy(question):
    chunks = retrieve_documents(question)

    if not chunks:
        return "No relevant company information found."

    context = "\n\n".join(
        chunk["content"] for chunk in chunks
    )

    return generate_answer(question, context)


def analyze_company_document():
    documents = load_documents()

    if not documents:
        return "No company documents available."

    results = []

    for document in documents:
        result = analyze_document(document)

        results.append({
            "filename": document["filename"],
            "analysis": result,
        })

    return results


def classify_ticket(ticket_text):
    if not ticket_text.strip():
        return {"error": "Ticket description cannot be empty."}

    category = category_model.predict([ticket_text])[0]
    sentiment = sentiment_model.predict([ticket_text])[0]

    entities = extract_entities(ticket_text)

    return {
        "ticket": ticket_text,
        "category": str(category),
        "sentiment": str(sentiment),
        "priority": classify_priority(ticket_text),
        "intent": classify_intent(ticket_text),
        "entities": entities.to_dict(),
    }


def request_sensitive_action(action_description, approved=False):
    if not action_description or not action_description.strip():
        return {
            "status": "error",
            "message": "Action description is required.",
        }

    if not approved:
        approval_id = f"approval-{len(PENDING_APPROVALS) + 1}"

        PENDING_APPROVALS[approval_id] = action_description

        return {
            "status": "pending_approval",
            "approval_id": approval_id,
            "message": "Human approval is required before this action.",
            "requested_action": action_description,
        }

    return {
        "status": "approved_simulation",
        "message": "Human approval received. Simulated action only; no external action was performed.",
        "action": action_description,
    }


def approve_action(approval_id, approved=False):
    action = PENDING_APPROVALS.get(approval_id)

    if action is None:
        return {
            "status": "error",
            "message": "Approval request not found.",
        }

    del PENDING_APPROVALS[approval_id]

    if not approved:
        return {
            "status": "rejected",
            "message": "Human reviewer rejected the action.",
            "action": action,
        }

    return request_sensitive_action(action, approved=True)


def execute_tool(tool_name, user_input=None, approved=False):
    if tool_name not in ALLOWED_TOOLS:
        return {
            "status": "blocked",
            "message": "Tool is not allowed.",
        }

    if tool_name == "search_policy":
        if not user_input:
            return {"status": "error", "message": "Question is required."}
        result = search_policy(user_input)

    elif tool_name == "analyze_document":
        result = analyze_company_document()

    elif tool_name == "classify_ticket":
        if not user_input:
            return {"status": "error", "message": "Ticket text is required."}
        result = classify_ticket(user_input)

    elif tool_name == "classify_priority":
        if not user_input:
            return {"status": "error", "message": "Ticket text is required."}
        result = classify_priority(user_input)

    elif tool_name == "classify_intent":
        if not user_input:
            return {"status": "error", "message": "Ticket text is required."}
        result = classify_intent(user_input)

    elif tool_name == "request_sensitive_action":
        result = request_sensitive_action(user_input, approved)

    return {
        "status": "success",
        "tool": tool_name,
        "result": result,
    }


def run_agent(tool_name, user_input=None, approved=False):
    valid, message = (
    check_input(user_input)
    if user_input is not None and user_input.strip()
    else (True, "")
    )
    if not valid:
        audit_log(tool_name, "blocked", message)
        return {"status": "blocked", "message": message}

    result = execute_tool(tool_name, user_input, approved)

    audit_log(
        tool_name,
        result["status"],
        result.get("result", result.get("message", "")),
    )

    return result



def choose_tool(user_input):
    text = user_input.lower()

    # Classify tickets before interpreting refund-related words.
    if any(word in text for word in [
        "classify this customer ticket",
        "classify this ticket",
        "classify ticket",
        "customer complaint",
        "customer issue",
        "ticket classification",
    ]):
        return "classify_ticket"

    if any(word in text for word in [
        "classify priority",
        "ticket priority",
        "priority of this ticket",
    ]):
        return "classify_priority"

    if any(word in text for word in [
        "classify intent",
        "ticket intent",
        "identify ticket intent",
    ]):
        return "classify_intent"

    # Require an explicit action request for sensitive operations.
    if any(phrase in text for phrase in [
        "issue a refund",
        "process a refund",
        "execute a refund",
        "transfer money",
        "make a payment",
    ]):
        return "request_sensitive_action"

    if any(word in text for word in [
        "analyze documents",
        "document analysis",
    ]):
        return "analyze_document"

    return "search_policy"

def run_react_agent(user_input, conversation_id="default", approved=False):
    valid, message = check_input(user_input)

    if not valid:
        audit_log("guardrail", "blocked", message, conversation_id)
        return {"status": "blocked", "message": message, "trace": []}

    memory = CONVERSATION_MEMORY.setdefault(conversation_id, [])

    if len(memory) >= 50:
        memory.pop(0)

    estimated_cost = 0.0
    trace = []

    for step in range(1, MAX_AGENT_STEPS + 1):
        if estimated_cost + ESTIMATED_COST_PER_STEP_USD > MAX_ESTIMATED_COST_USD:
            return {
                "status": "cost_limit_reached",
                "message": "Agent execution budget reached.",
                "trace": trace,
            }

        tool_name = choose_tool(user_input)
        estimated_cost += ESTIMATED_COST_PER_STEP_USD

        trace.append({
            "step": step,
            "thought": "Select the permitted tool based on the user request.",
            "action": tool_name,
        })

        result = execute_tool(tool_name, user_input, approved)

        trace.append({
            "step": step,
            "observation": result,
        })

        audit_log(tool_name, result["status"], result, conversation_id)

        memory.append({
            "question": user_input,
            "tool": tool_name,
            "result": result,
        })

        return {
            "status": result["status"],
            "conversation_id": conversation_id,
            "tool": tool_name,
            "result": result,
            "trace": trace,
            "steps_used": step,
            "estimated_cost_usd": round(estimated_cost, 6),
            "memory_messages": len(memory),
        }

    return {
        "status": "max_steps_reached",
        "trace": trace,
    }


if __name__ == "__main__":
    print("Enterprise AI - Controlled ReAct Agent")
    print("--------------------------------------")

    print("\nAvailable Tools:")
    for tool in sorted(ALLOWED_TOOLS):
        print("-", tool)

    user_input = input("\nEnter your request: ").strip()

    result = run_react_agent(user_input)

    print("\nAgent Result:")
    print(json.dumps(result, indent=2, default=str))
