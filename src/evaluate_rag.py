
import asyncio
import csv
import json
from pathlib import Path

import instructor
from openai import OpenAI

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)

import rag_pipeline


# --------------------------------------------------
# PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_FILE = BASE_DIR / "data" / "evaluation" / "rag_golden_dataset.json"
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"

CHUNKS_FILE = (
    BASE_DIR / "outputs" / "rag_results" / "document_chunks.json"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "rag_evaluation"

OUTPUT_CSV = OUTPUT_DIR / "ragas_results.csv"
OUTPUT_REPORT = OUTPUT_DIR / "ragas_report.txt"

OLLAMA_URL = "http://localhost:11434/v1"
MODEL_NAME = "qwen2.5:1.5b"

FALLBACK_ANSWERS = [
    "I could not find this information in the company documents.",
    "I could not find relevant information in the company documents.",
]

METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]


# --------------------------------------------------
# CREATE EVALUATION METRICS
# --------------------------------------------------

def create_evaluation_metrics():

    ollama_client = OpenAI(
        base_url=OLLAMA_URL,
        api_key="ollama",
    )

    evaluator_llm = llm_factory(
        model=MODEL_NAME,
        client=ollama_client,
        provider="openai",
        mode=instructor.Mode.JSON,
        temperature=0,
    )

    evaluator_embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        normalize_embeddings=True,
    )

    metrics = {
        "faithfulness": Faithfulness(
            llm=evaluator_llm
        ),

        "answer_relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        ),

        "context_precision": ContextPrecision(
            llm=evaluator_llm
        ),

        "context_recall": ContextRecall(
            llm=evaluator_llm
        ),
    }

    return metrics, ollama_client


# --------------------------------------------------
# EVALUATE ONE METRIC
# --------------------------------------------------

async def evaluate_metric(
    metrics,
    metric_name,
    question,
    answer,
    contexts,
    reference,
):

    if metric_name == "faithfulness":

        result = await metrics["faithfulness"].ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
        )

    elif metric_name == "answer_relevancy":

        result = await metrics["answer_relevancy"].ascore(
            user_input=question,
            response=answer,
        )

    elif metric_name == "context_precision":

        result = await metrics["context_precision"].ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts,
        )

    elif metric_name == "context_recall":

        result = await metrics["context_recall"].ascore(
            user_input=question,
            retrieved_contexts=contexts,
            reference=reference,
        )

    else:
        raise ValueError(f"Unknown metric: {metric_name}")

    return result.value


# --------------------------------------------------
# GET RETRIEVED SOURCE FILENAMES
# --------------------------------------------------

def get_source_filename(chunk):

    filename = (
        chunk.get("filename")
        or chunk.get("source")
        or chunk.get("file_name")
    )

    if filename:
        return str(filename)

    metadata = chunk.get("metadata", {})

    if isinstance(metadata, dict):
        filename = (
            metadata.get("filename")
            or metadata.get("source")
            or metadata.get("file_name")
        )

        if filename:
            return str(filename)

    return "unknown"


# --------------------------------------------------
# LOAD CORPUS INFORMATION
# --------------------------------------------------

def get_corpus_information():

    document_count = len(
        list(DOCUMENTS_DIR.glob("*.txt"))
    )

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    chunk_count = len(chunks)

    return document_count, chunk_count


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_FILE}"
        )

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Document chunks not found: {CHUNKS_FILE}"
        )

    with open(
        DATASET_FILE,
        "r",
        encoding="utf-8",
    ) as file:

        dataset = json.load(file)

    questions = dataset["questions"]

    document_count, chunk_count = get_corpus_information()

    print("\n" + "=" * 60)
    print("ENTERPRISE AI - RAGAS EVALUATION")
    print("=" * 60)

    print(f"RAGAS evaluation questions: {len(questions)}")
    print(f"Knowledge base documents: {document_count}")
    print(f"Indexed document chunks: {chunk_count}")
    print(f"LLM evaluator: {MODEL_NAME}")
    print("Embedding model: all-MiniLM-L6-v2")
    print("RAGAS version: 0.4.4")

    print("\nInitializing evaluation metrics...")

    metrics, ollama_client = create_evaluation_metrics()

    results = []

    try:

        for index, item in enumerate(questions, start=1):

            question = item["question"]
            reference = item["answer"]
            supported = item["supported"]

            print("\n" + "-" * 60)
            print(f"Question {index}/{len(questions)}")
            print(f"Question: {question}")

            # ------------------------------------------
            # RETRIEVE DOCUMENTS FROM EXPANDED RAG
            # ------------------------------------------

            retrieved = rag_pipeline.retrieve_documents(
                question,
                top_k=3,
            )

            contexts = [
                chunk["content"]
                for chunk in retrieved
                if chunk.get("content")
            ]

            source_files = sorted({
                get_source_filename(chunk)
                for chunk in retrieved
            })

            # ------------------------------------------
            # GENERATE ANSWER
            # ------------------------------------------

            if contexts:

                combined_context = "\n\n".join(contexts)

                answer = rag_pipeline.generate_answer(
                    question,
                    combined_context,
                )

            else:

                answer = FALLBACK_ANSWERS[0]

            print(f"Retrieved chunks: {len(contexts)}")
            print(f"Retrieved sources: {source_files}")
            print(f"Generated answer: {answer}")

            # ------------------------------------------
            # STORE RESULT
            # ------------------------------------------

            row = {
                "question": question,
                "expected_answer": reference,
                "generated_answer": answer,
                "supported": supported,
                "retrieved_chunks": len(contexts),
                "retrieved_sources": "; ".join(source_files),
                "faithfulness": "",
                "answer_relevancy": "",
                "context_precision": "",
                "context_recall": "",
                "abstention_correct": "",
            }

            # ------------------------------------------
            # EVALUATE SUPPORTED QUESTIONS
            # ------------------------------------------

            if supported:

                for metric_name in METRIC_NAMES:

                    try:

                        score = asyncio.run(
                            evaluate_metric(
                                metrics,
                                metric_name,
                                question,
                                answer,
                                contexts,
                                reference,
                            )
                        )

                        row[metric_name] = round(
                            float(score),
                            4,
                        )

                        print(
                            f"{metric_name}: {row[metric_name]}"
                        )

                    except Exception as error:

                        print(
                            f"WARNING: {metric_name} failed: {error}"
                        )

            # ------------------------------------------
            # EVALUATE UNSUPPORTED QUESTIONS
            # ------------------------------------------

            else:

                answer_lower = answer.lower()

                abstained = (
                    not contexts
                    or any(
                        fallback.lower() in answer_lower
                        for fallback in FALLBACK_ANSWERS
                    )
                )

                row["abstention_correct"] = abstained

                print(
                    f"Correct abstention: {abstained}"
                )

            results.append(row)

    finally:

        print("\nClosing evaluation clients...")

        try:
            rag_pipeline.client.close()
        except Exception as error:
            print(f"Qdrant client close warning: {error}")

        try:
            ollama_client.close()
        except Exception as error:
            print(f"Ollama client close warning: {error}")

    # --------------------------------------------------
    # SAVE CSV RESULTS
    # --------------------------------------------------

    fieldnames = [
        "question",
        "expected_answer",
        "generated_answer",
        "supported",
        "retrieved_chunks",
        "retrieved_sources",
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "abstention_correct",
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nCSV saved: {OUTPUT_CSV}")

    # --------------------------------------------------
    # CALCULATE AVERAGE METRICS
    # --------------------------------------------------

    supported_results = [
        row
        for row in results
        if row["supported"]
    ]

    unsupported_results = [
        row
        for row in results
        if not row["supported"]
    ]

    averages = {}

    for metric_name in METRIC_NAMES:

        scores = [
            float(row[metric_name])
            for row in supported_results
            if row[metric_name] != ""
        ]

        averages[metric_name] = (
            sum(scores) / len(scores)
            if scores
            else None
        )

    abstention_results = [
        row["abstention_correct"]
        for row in unsupported_results
        if row["abstention_correct"] != ""
    ]

    correct_abstentions = sum(
        abstention_results
    )

    total_abstention_checks = len(
        abstention_results
    )

    # --------------------------------------------------
    # GENERATE TEXT REPORT
    # --------------------------------------------------

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8",
    ) as file:

        file.write("=" * 60 + "\n")
        file.write("ENTERPRISE AI - RAGAS EVALUATION REPORT\n")
        file.write("=" * 60 + "\n\n")

        file.write("EVALUATION CONFIGURATION\n")
        file.write("-" * 30 + "\n")

        file.write(f"RAGAS version: 0.4.4\n")
        file.write(f"LLM evaluator: {MODEL_NAME}\n")
        file.write(
            "Embedding model: sentence-transformers/all-MiniLM-L6-v2\n"
        )

        file.write(
            f"Total questions: {len(questions)}\n"
        )

        file.write(
            f"Supported questions: {len(supported_results)}\n"
        )

        file.write(
            f"Unsupported questions: {len(unsupported_results)}\n\n"
        )

        file.write("EXPANDED KNOWLEDGE BASE\n")
        file.write("-" * 30 + "\n")

        file.write(
            f"Documents loaded: {document_count}\n"
        )

        file.write(
            f"Indexed text chunks: {chunk_count}\n"
        )

        file.write(
            "Vector dimensions: 384\n"
        )

        file.write(
            "Vector database: Qdrant\n"
        )

        file.write(
            "Retrieval: Hybrid vector + BM25 + RRF\n\n"
        )

        file.write("AVERAGE RAGAS METRICS\n")
        file.write("-" * 30 + "\n")

        for metric_name, score in averages.items():

            if score is not None:

                file.write(
                    f"{metric_name}: {score:.4f}\n"
                )

            else:

                file.write(
                    f"{metric_name}: No successful scores\n"
                )

        file.write("\nUNSUPPORTED QUESTION EVALUATION\n")
        file.write("-" * 30 + "\n")

        file.write(
            f"Correct abstentions: {correct_abstentions}\n"
        )

        file.write(
            f"Evaluated abstentions: {total_abstention_checks}\n"
        )

        if total_abstention_checks:

            abstention_rate = (
                correct_abstentions
                / total_abstention_checks
            )

            file.write(
                f"Correct abstention rate: {abstention_rate:.4f}\n"
            )

        file.write("\nKNOWLEDGE BASE NOTES\n")
        file.write("-" * 30 + "\n")

        file.write(
            "The expanded knowledge base contains the original "
            "sample policy and synthetic demonstration documents.\n"
        )

        file.write(
            "The 25-question golden dataset is retained for "
            "comparison with the earlier evaluation.\n"
        )

        file.write(
            "The evaluation is preliminary and does not establish "
            "production-level RAG performance.\n"
        )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("RAGAS EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Documents: {document_count}")
    print(f"Chunks: {chunk_count}")
    print(f"Questions evaluated: {len(results)}")

    print("\nAverage RAGAS Metrics:")

    for metric_name, score in averages.items():

        if score is not None:
            print(f"{metric_name}: {score:.4f}")
        else:
            print(f"{metric_name}: No successful scores")

    print(
        f"\nCorrect abstentions: "
        f"{correct_abstentions}/{total_abstention_checks}"
    )

    print(f"\nCSV report: {OUTPUT_CSV}")
    print(f"Text report: {OUTPUT_REPORT}")

    print("\nEvaluation finished successfully.")


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()


