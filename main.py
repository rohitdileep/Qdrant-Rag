from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from qdrant_rag import COLLECTION, build_filter, cached_answer, client, colbert_rerank



app = FastAPI(
    title="Qdrant RAG API",
    description="Hybrid (dense + BM25) retrieval with ColBERT reranking over Qdrant.",
    version="1.1.0",
)


class AskRequest(BaseModel):
    """The question, plus optional filters. Leave a filter empty to not filter on it."""

    question: str = Field(..., min_length=1, description="The question to answer")
    title: str | None = Field(None, description="Exact PDF title, e.g. Guidance Note: Data Incident Management")
    page_from: int | None = Field(None, description="First page to include")
    page_to: int | None = Field(None, description="Last page to include")

    # Treat an empty value "" the same as "not sent"
    @field_validator("title", "page_from", "page_to", mode="before")
    @classmethod
    def empty_means_none(cls, value):
        return None if value == "" else value

    def to_qdrant_filter(self):
        return build_filter(title=self.title, page_from=self.page_from, page_to=self.page_to)


class AskResponse(BaseModel):
    question: str
    answer: str


class RetrieveRequest(AskRequest):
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


# The inputs are query parameters (Query()), so Swagger shows one input box per field.
# Plain `def` (not async): the RAG chain is blocking, so FastAPI runs it in a threadpool.
@app.post("/ask", response_model=AskResponse)
def ask(req: Annotated[AskRequest, Query()]):
    try:
        result = cached_answer(req.question, req.to_qdrant_filter())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG pipeline failed: {e}")
    return AskResponse(question=req.question, answer=result)


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: Annotated[RetrieveRequest, Query()]):
    try:
        docs = colbert_rerank(
            req.question,
            req.to_qdrant_filter(),
            candidate_k=req.candidate_k,
            final_k=req.final_k,
        )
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
