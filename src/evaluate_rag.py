import instructor
import asyncio
import csv
import json
from pathlib import Path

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


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_FILE = BASE_DIR / "data/evaluation/rag_golden_dataset.json"
OUTPUT_DIR = BASE_DIR / "outputs/rag_evaluation"

OUTPUT_CSV = OUTPUT_DIR / "ragas_results.csv"
OUTPUT_REPORT = OUTPUT_DIR / "ragas_report.txt"

OLLAMA_URL = "http://localhost:11434/v1"
MODEL_NAME = "qwen2.5:1.5b"

FALLBACK_ANSWER = (
    "I could not find this information in the company documents."
)


def create_evaluation_metrics():

    # Connect RAGAS to local Ollama.
    ollama_client = OpenAI(
        base_url=OLLAMA_URL,
        api_key="ollama"
    )

    evaluator_llm = llm_factory(
        model=MODEL_NAME,
        client=ollama_client,
        provider="openai",
        mode=instructor.Mode.JSON,
        temperature=0
    )

    # Reuse the existing embedding model.
    evaluator_embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        normalize_embeddings=True
    )

    metrics = {
        "faithfulness": Faithfulness(llm=evaluator_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings
        ),
        "context_precision": ContextPrecision(
            llm=evaluator_llm
        ),
        "context_recall": ContextRecall(
            llm=evaluator_llm
        )
    }

    return metrics, ollama_client


async def evaluate_metric(metric, question, answer, contexts, reference):

    if metric == "faithfulness":
        result = await metrics["faithfulness"].ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts
        )

    elif metric == "answer_relevancy":
        result = await metrics["answer_relevancy"].ascore(
            user_input=question,
            response=answer
        )

    elif metric == "context_precision":
        result = await metrics["context_precision"].ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

    elif metric == "context_recall":
        result = await metrics["context_recall"].ascore(
            user_input=question,
            retrieved_contexts=contexts,
            reference=reference
        )

    return result.value


def main():

    global metrics

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(DATASET_FILE, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    metrics, ollama_client = create_evaluation_metrics()

    results = []

    print("\nEnterprise AI - RAGAS Evaluation")
    print("--------------------------------")
    print("RAGAS version: 0.4.4")
    print("Evaluation model:", MODEL_NAME)
    print("Total questions:", len(dataset["questions"]))

    try:

        for index, item in enumerate(dataset["questions"], start=1):

            question = item["question"]
            reference = item["answer"]
            supported = item["supported"]

            print(f"\n[{index}/{len(dataset['questions'])}] {question}")

            retrieved = rag_pipeline.retrieve_documents(
                question,
                top_k=3
            )

            contexts = [
                chunk["content"]
                for chunk in retrieved
            ]

            if contexts:
                context = "\n\n".join(contexts)
                answer = rag_pipeline.generate_answer(
                    question,
                    context
                )
            else:
                answer = FALLBACK_ANSWER

            print("Answer:", answer)
            print("Retrieved chunks:", len(contexts))

            row = {
                "question": question,
                "expected_answer": reference,
                "generated_answer": answer,
                "supported": supported,
                "retrieved_chunks": len(contexts),
                "faithfulness": "",
                "answer_relevancy": "",
                "context_precision": "",
                "context_recall": "",
                "abstention_correct": ""
            }

            if supported:

                for metric_name in metrics:

                    try:
                        score = asyncio.run(
                            evaluate_metric(
                                metric_name,
                                question,
                                answer,
                                contexts,
                                reference
                            )
                        )

                        row[metric_name] = round(
                            float(score), 4
                        )

                        print(
                            metric_name,
                            ":",
                            row[metric_name]
                        )

                    except Exception as error:
                        print(
                            "Metric error:",
                            metric_name,
                            str(error)[:250]
                        )

            else:

                abstained = (
                    not contexts
                    or FALLBACK_ANSWER.lower() in answer.lower()
                )

                row["abstention_correct"] = abstained

                print("Unsupported question:", True)
                print("Correct abstention:", abstained)

            results.append(row)

    finally:
        rag_pipeline.client.close()
        ollama_client.close()

    # Save detailed CSV.
    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    # Calculate average scores using successful metric results.
    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall"
    ]

    averages = {}

    for name in metric_names:

        values = [
            row[name]
            for row in results
            if isinstance(row[name], (int, float))
        ]

        averages[name] = (
            round(sum(values) / len(values), 4)
            if values else None
        )

    unsupported_results = [
        row for row in results
        if row["supported"] is False
    ]

    correct_abstentions = sum(
        row["abstention_correct"] is True
        for row in unsupported_results
    )

    # Save evaluation report.
    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("ENTERPRISE AI - RAGAS EVALUATION REPORT\n")
        file.write("=" * 45 + "\n\n")

        file.write(f"Total questions: {len(results)}\n")
        file.write(f"Supported questions: {dataset['supported_questions']}\n")
        file.write(f"Unsupported questions: {dataset['unsupported_questions']}\n\n")

        file.write("AVERAGE RAGAS METRICS\n")
        file.write("-" * 30 + "\n")

        for name, value in averages.items():
            file.write(f"{name}: {value}\n")

        file.write("\nUNSUPPORTED QUESTION EVALUATION\n")
        file.write("-" * 30 + "\n")

        file.write(
            f"Correct abstentions: {correct_abstentions}/"
            f"{len(unsupported_results)}\n"
        )

        file.write(
            "\nNote: Unsupported questions are evaluated separately. "
            "RAGAS metrics are calculated only for supported questions.\n"
        )

        file.write(
            "The results are preliminary because the current policy "
            "corpus contains only a small number of document chunks.\n"
        )

    print("\n--------------------------------")
    print("RAGAS EVALUATION COMPLETED")
    print("--------------------------------")

    print("\nAverage metrics:")

    for name, value in averages.items():
        print(f"{name}: {value}")

    print(
        "\nCorrect abstentions:",
        f"{correct_abstentions}/{len(unsupported_results)}"
    )

    print("\nCSV:", OUTPUT_CSV)
    print("Report:", OUTPUT_REPORT)


if __name__ == "__main__":
    main()
