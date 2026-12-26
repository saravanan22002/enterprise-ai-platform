
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"


def generate_response(prompt):
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        return result["response"]

    except requests.exceptions.RequestException as error:
        return f"Ollama connection error: {error}"


if __name__ == "__main__":
    print("Enterprise AI - Ollama Client")
    print("-----------------------------")

    question = "Explain artificial intelligence in simple words."

    print("\nQuestion:", question)

    answer = generate_response(question)

    print("\nLLM Response:")
    print(answer)
