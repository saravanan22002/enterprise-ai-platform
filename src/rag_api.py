import json

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag_pipeline import retrieve_documents, generate_answer


FALLBACK = (
    "I could not find relevant information "
    "in the company documents."
)


app = FastAPI(
    title="Enterprise AI Customer Intelligence API",
    description="RAG-powered company document question-answering API",
    version="2.0.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000
    )


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]


def process_question(question: str):

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty")

    retrieved_chunks = retrieve_documents(question)

    if not retrieved_chunks:
        return {
            "question": question,
            "answer": FALLBACK,
            "sources": []
        }

    context = "\n\n".join(
        chunk["content"]
        for chunk in retrieved_chunks
    )

    answer = generate_answer(question, context)

    sources = sorted(set(
        chunk["filename"]
        for chunk in retrieved_chunks
    ))

    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "Enterprise AI Customer Intelligence API",
        "version": "2.0.0"
    }


@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):

    try:
        result = process_question(request.question)

        return QuestionResponse(**result)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process question: {str(error)}"
        )


@app.post("/ask/async", response_model=QuestionResponse)
async def ask_question_async(request: QuestionRequest):

    try:
        result = await run_in_threadpool(
            process_question,
            request.question
        )

        return QuestionResponse(**result)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process question: {str(error)}"
        )


@app.post("/ask/stream")
async def ask_question_stream(request: QuestionRequest):

    try:
        result = await run_in_threadpool(
            process_question,
            request.question
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process question: {str(error)}"
        )

    async def generate_stream():

        # Send source information first.
        yield json.dumps({
            "type": "sources",
            "sources": result["sources"]
        }) + "\n"

        # Stream the already validated answer in chunks.
        answer = result["answer"]
        chunk_size = 32

        for index in range(0, len(answer), chunk_size):

            chunk = answer[index:index + chunk_size]

            yield json.dumps({
                "type": "token",
                "content": chunk
            }) + "\n"

        yield json.dumps({
            "type": "done"
        }) + "\n"

    return StreamingResponse(
        generate_stream(),
        media_type="application/x-ndjson"
    )
