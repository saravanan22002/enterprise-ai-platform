
from pathlib import Path
import joblib

from rag_pipeline import retrieve_documents, generate_answer
from document_loader import load_documents
from document_analyzer import analyze_document


BASE_DIR = Path(__file__).resolve().parent.parent

CATEGORY_MODEL_PATH = BASE_DIR / "models" / "ticket_classifier.joblib"
SENTIMENT_MODEL_PATH = BASE_DIR / "models" / "sentiment_model.joblib"


# Load existing trained ML models
category_model = joblib.load(CATEGORY_MODEL_PATH)
sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)


# Allowed agent tools
ALLOWED_TOOLS = {
    "search_policy",
    "analyze_document",
    "classify_ticket"
}


def search_policy(question):

    chunks = retrieve_documents(question)

    if not chunks:
        return "No relevant company information found."

    context = "\n\n".join(
        chunk["content"] for chunk in chunks
    )

    answer = generate_answer(question, context)

    return answer


def analyze_company_document():

    documents = load_documents()

    if not documents:
        return "No company documents available."

    results = []

    for document in documents:
        result = analyze_document(document)

        results.append({
            "filename": document["filename"],
            "analysis": result
        })

    return results


def classify_ticket(ticket_text):

    if not ticket_text.strip():
        return {"error": "Ticket description cannot be empty."}

    category = category_model.predict([ticket_text])[0]
    sentiment = sentiment_model.predict([ticket_text])[0]

    return {
        "ticket": ticket_text,
        "category": str(category),
        "sentiment": str(sentiment)
    }


def run_agent(tool_name, user_input=None):

    if tool_name not in ALLOWED_TOOLS:
        return {
            "status": "blocked",
            "message": "Tool is not allowed."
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

    return {
        "status": "success",
        "tool": tool_name,
        "result": result
    }


if __name__ == "__main__":

    print("Enterprise AI - Controlled Agent")
    print("--------------------------------")

    print("\nAvailable Tools:")
    for tool in sorted(ALLOWED_TOOLS):
        print("-", tool)

    selected_tool = input("\nEnter tool name: ").strip()

    user_input = None

    if selected_tool in ("search_policy", "classify_ticket"):
        user_input = input("Enter your question or ticket: ").strip()

    result = run_agent(selected_tool, user_input)

    print("\nAgent Result:")
    print(result)
