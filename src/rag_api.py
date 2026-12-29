
import json
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag_pipeline import retrieve_documents, generate_answer
from database import (
    initialize_database,
    save_conversation,
    get_conversation_history,
)


FALLBACK = (
    "I could not find relevant information "
    "in the company documents."
)


app = FastAPI(
    title="Enterprise AI Customer Intelligence API",
    description="RAG-powered API with PostgreSQL conversation history",
    version="3.0.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=1000
    )
    conversation_id: UUID | None = None


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    conversation_id: UUID


class HistoryResponse(BaseModel):
    conversation_id: UUID
    total_messages: int
    history: list[dict]


@app.on_event("startup")
def startup_event():
    """Initialize PostgreSQL tables when the API starts."""
    initialize_database()


def process_question(question: str):
    """Retrieve documents and generate a grounded answer."""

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


def process_and_save(question: str, conversation_id: UUID):
    """Process a question and persist its answer."""

    result = process_question(question)

    save_conversation(
        conversation_id=conversation_id,
        question=result["question"],
        answer=result["answer"],
        sources=result["sources"],
    )

    result["conversation_id"] = conversation_id

    return result


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": "Enterprise AI Customer Intelligence API",
        "version": "3.0.0"
    }


@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):

    conversation_id = request.conversation_id or uuid4()

    try:
        result = process_and_save(
            request.question,
            conversation_id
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


@app.post("/ask/async", response_model=QuestionResponse)
async def ask_question_async(request: QuestionRequest):

    conversation_id = request.conversation_id or uuid4()

    try:
        result = await run_in_threadpool(
            process_and_save,
            request.question,
            conversation_id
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

    conversation_id = request.conversation_id or uuid4()

    try:
        result = await run_in_threadpool(
            process_and_save,
            request.question,
            conversation_id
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

        yield json.dumps({
            "type": "conversation",
            "conversation_id": str(conversation_id)
        }) + "\n"

        yield json.dumps({
            "type": "sources",
            "sources": result["sources"]
        }) + "\n"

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


@app.get(
    "/history/{conversation_id}",
    response_model=HistoryResponse
)
async def conversation_history(conversation_id: UUID):

    try:
        records = await run_in_threadpool(
            get_conversation_history,
            conversation_id
        )

        return HistoryResponse(
            conversation_id=conversation_id,
            total_messages=len(records),
            history=records
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to retrieve conversation history: {str(error)}"
        )
