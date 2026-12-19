from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator

from qdrant_rag import COLLECTION, answer, build_filter, client, colbert_rerank


app = FastAPI(
    title="Qdrant RAG API",
    description="Hybrid (dense + BM25) retrieval with ColBERT reranking over Qdrant.",
    version="1.1.0",
)


class FilterFields(BaseModel):
    """Optional metadata filters. Every field given must match (AND); leave all empty for no filter."""

    title: str | list[str] | None = Field(
        None,
        description="PDF title, or a list of titles to match any of",
        examples=["Guidance Note: Data Incident Management"],
    )
    document_title: str | list[str] | None = Field(
        None, description="File name without extension, or a list of them"
    )
    page_from: int | None = Field(None, ge=1, description="First page to include")
    page_to: int | None = Field(None, ge=1, description="Last page to include")

    @field_validator("title", "document_title", "page_from", "page_to", mode="before")
    @classmethod
    def blank_means_no_filter(cls, value):
        # Forms and Swagger often send "" or [""] for fields left empty: treat them as not set.
        if isinstance(value, str):
            return value.strip() or None
        if isinstance(value, list):
            cleaned = [v.strip() if isinstance(v, str) else v for v in value]
            cleaned = [v for v in cleaned if v not in ("", None)]
            return cleaned or None
        return value

    @model_validator(mode="after")
    def check_page_range(self):
        if self.page_from is not None and self.page_to is not None and self.page_from > self.page_to:
            raise ValueError("page_from must be less than or equal to page_to")
        return self

    def to_qdrant_filter(self):
        return build_filter(
            title=self.title,
            document_title=self.document_title,
            page_from=self.page_from,
            page_to=self.page_to,
        )


class AskRequest(FilterFields):
    # Example body shown in Swagger "Try it out": only the question, so no filter is applied by accident.
    model_config = {"json_schema_extra": {"examples": [{"question": "What is a data incident?"}]}}

    question: str = Field(..., min_length=1, description="The question to answer")


class AskResponse(BaseModel):
    question: str
    answer: str


class RetrieveRequest(FilterFields):
    model_config = {"json_schema_extra": {"examples": [{"question": "What is a data incident?"}]}}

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
        result = answer(req.question, req.to_qdrant_filter())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG pipeline failed: {e}")
    return AskResponse(question=req.question, answer=result)


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest):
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
