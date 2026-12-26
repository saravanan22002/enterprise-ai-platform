
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_pipeline import retrieve_documents, generate_answer

app = FastAPI(
    title="Enterprise AI Customer Intelligence API",
    description="RAG-powered company document question-answering API",
    version="1.0.0"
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


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "Enterprise AI Customer Intelligence API"
    }


@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        retrieved_chunks = retrieve_documents(question)

        if not retrieved_chunks:
            return QuestionResponse(
                question=question,
                answer="I could not find relevant information in the company documents.",
                sources=[]
            )

        context = "\n\n".join(
            chunk["content"]
            for chunk in retrieved_chunks
        )

        answer = generate_answer(question, context)

        sources = list(set(
            chunk["filename"]
            for chunk in retrieved_chunks
        ))

        return QuestionResponse(
            question=question,
            answer=answer,
            sources=sources
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process question: {str(error)}"
        )
