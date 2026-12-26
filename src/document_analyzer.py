
from pathlib import Path

from document_loader import load_documents
from ollama_client import generate_response

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs" / "llm_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_document(document):

    prompt = f"""
You are a careful enterprise document analysis assistant.

Analyze the company document provided below.

IMPORTANT ACCURACY RULES:
- Use ONLY facts explicitly written in the document.
- Never invent, assume, or calculate deadlines.
- Do not transfer a deadline from one policy topic to another.
- Keep each deadline connected to its exact purpose.
- If a deadline is not explicitly mentioned, write:
  "No specific deadline stated in the document."
- Do not interpret refund-processing time as a customer complaint
  response time.
- If information is missing, clearly say it is not specified.

Provide these sections:

1. DOCUMENT SUMMARY
Write a short summary based only on the document.

2. KEY POLICY POINTS
List the important policies accurately.

3. IMPORTANT DEADLINES
For every deadline:
- State the exact time period.
- Explain what activity it applies to.
- Do not assign it to any other activity.
- Include only explicitly stated deadlines.

4. MAIN BUSINESS TOPICS
List the main topics discussed in the document.

Before providing the final answer, verify that every deadline
and factual statement is supported by the document.

DOCUMENT:
{document["content"]}
"""

    return generate_response(prompt)


if __name__ == "__main__":

    print("Enterprise AI - Document Analyzer")
    print("---------------------------------")

    documents = load_documents()

    for document in documents:

        print("\nAnalyzing:", document["filename"])

        result = analyze_document(document)

        output_file = (
            OUTPUT_DIR /
            f"{Path(document['filename']).stem}_analysis.txt"
        )

        output_file.write_text(
            result,
            encoding="utf-8"
        )

        print("\nAnalysis Result:")
        print(result)

        print("\nSaved:", output_file)

    print("\nDocument analysis completed!")
