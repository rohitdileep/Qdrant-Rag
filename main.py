from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from qdrant_rag import COLLECTION, answer, client, colbert_rerank


app = FastAPI(
    title="Qdrant RAG API",
    description="Hybrid (dense + BM25) retrieval with ColBERT reranking over Qdrant.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The question to answer")


class AskResponse(BaseModel):
    question: str
    answer: str


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1)
    candidate_k: int = Field(20, ge=1, le=100, description="Docs fetched before reranking")
    final_k: int = Field(5, ge=1, le=50, description="Docs returned after reranking")


class Source(BaseModel):
    content: str
    score: float | None = None
    metadata: dict


class RetrieveResponse(BaseModel):
    question: str
    sources: list[Source]


@app.get("/")
def root():
    return {"message": "Qdrant RAG API is running. See /docs for usage."}


@app.get("/health")
def health():
    try:
        info = client.get_collection(COLLECTION)
        return {"status": "ok", "collection": COLLECTION, "points": info.points_count}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Qdrant unavailable: {e}")


# Plain `def` (not async): the RAG chain is blocking, so FastAPI runs it in a threadpool.
@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        result = answer(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG pipeline failed: {e}")
    return AskResponse(question=req.question, answer=result)


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest):
    try:
        docs = colbert_rerank(req.question, candidate_k=req.candidate_k, final_k=req.final_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")
    return RetrieveResponse(
        question=req.question,
        sources=[
            Source(
                content=doc.page_content,
                score=doc.metadata.get("colbert_score"),
                metadata={k: v for k, v in doc.metadata.items() if k != "colbert_score"},
            )
            for doc in docs
        ],
    )


