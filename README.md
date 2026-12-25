# Qdrant RAG API

A question-answering API over PDF documents, built with FastAPI. It combines:

- **Hybrid search** in Qdrant: dense vectors (BGE) + sparse BM25, fused with LangChain's `EnsembleRetriever`
- **ColBERT reranking** (MaxSim over token embeddings) to pick the best chunks
- **Metadata filtering** by document title and page range, applied inside Qdrant
- **Semantic cache** in Redis, so similar questions are answered without calling the LLM
- **Guardrails** with NeMo Guardrails: off-topic or unsafe questions and answers are blocked
- **Chat logging** to PostgreSQL, with `/history` and `/stats` endpoints

The sample data is two guidance notes from the OCHA Centre for Humanitarian Data, in `data/`.

## How a question is answered

```mermaid
flowchart LR
    Q[POST /ask] --> IN{Input rail}
    IN -- blocked --> R[Refusal]
    IN -- ok --> C{Redis cache}
    C -- hit --> A[Answer]
    C -- miss --> S[Hybrid search<br/>dense + BM25<br/>+ metadata filter]
    S --> RR[ColBERT rerank<br/>top 5]
    RR --> LLM[LLM answer]
    LLM --> OUT{Output rail}
    OUT -- blocked --> R
    OUT -- ok --> SAVE[Store in cache] --> A
    A --> LOG[(PostgreSQL log)]
    R --> LOG
```

Only answers that pass the output rail are cached. Blocked questions are logged too.

## Project structure

| File | What it does |
|---|---|
| `qdrant_rag.ipynb` | Step by step: loads the PDFs, creates the collection and indexes, uploads chunks, then tests retrieval, filtering, caching and guardrails |
| `qdrant_rag.py` | The RAG engine: embeddings, hybrid search, `build_filter()`, `colbert_rerank()`, prompt, LLM, Redis cache |
| `gaurdrails.py` | `guarded_answer()`: input rail, cache, RAG, output rail |
| `config/` | NeMo Guardrails settings and the self-check prompts that define what is allowed |
| `db.py` | PostgreSQL table `chat_logs` (SQLAlchemy), `save_chat()`, `get_history()`, `get_stats()` |
| `main.py` | FastAPI app and endpoints |
| `qdrant_rag_advance.ipynb` | Earlier experiments |

## Setup

You need Python 3.11, and accounts or local installs for:

- **Qdrant**: a [Qdrant Cloud](https://cloud.qdrant.io) free cluster works
- **OpenAI**: an API key
- **Redis with the search module**: [Redis Cloud](https://redis.io/try-free/) free tier, or Redis Stack locally. Plain Redis without search does not work for the semantic cache.
- **PostgreSQL**: any version with `JSONB` (9.4+). Create an empty database, e.g. `qdrant_rag`. The table is created when the app starts.

### 1. Install

```bash
python -m venv myenv
myenv\Scripts\activate            # Windows
# source myenv/bin/activate       # macOS / Linux

pip install fastapi uvicorn qdrant-client langchain-qdrant langchain-openai \
    langchain-community langchain-classic langchain-text-splitters fastembed \
    numpy pypdf python-dotenv redisvl nemoguardrails sqlalchemy "psycopg[binary]" \
    ipykernel nest_asyncio
```

### 2. Configure

```bash
cp .env.example .env
```

Fill in your own values in `.env`. It is in `.gitignore`, so it is never committed.

### 3. Build the Qdrant collection

Open `qdrant_rag.ipynb` and run the cells in order. The first time, the models download (a few hundred MB).

**On a new cluster, run cell 2 (payload indexes) after cell 5 (create collection)**: the indexes need the collection to exist first. Cell 6 uploads the 58 chunks. It uses stable IDs, so running it again does not create duplicates.

### 4. Run the API

```bash
uvicorn main:app --reload
```

Open http://localhost:8000/docs to try every endpoint in the browser.

## Endpoints

All inputs are query parameters, so Swagger shows one input box per field. Leave a filter empty to not filter on it.

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Checks the Qdrant connection and shows the number of points |
| POST | `/ask` | Answers a question. Params: `question` (required), `title`, `page_from`, `page_to` |
| POST | `/retrieve` | Returns the reranked chunks without calling the LLM. Same params plus `candidate_k`, `final_k` |
| GET | `/history` | Latest saved questions and answers. Param: `limit` |
| GET | `/stats` | Totals: questions, cache hits, blocked, average latency |

Example:

```bash
curl -X POST "http://localhost:8000/ask?question=What%20is%20a%20data%20incident%3F&title=Guidance%20Note%3A%20Data%20Incident%20Management"
```

```json
{
  "question": "What is a data incident?",
  "answer": "A data incident is an event involving the management of data that has caused, or could cause, harm to crisis-affected people, ...",
  "blocked": false,
  "cache_hit": false,
  "sources": [{"title": "Guidance Note: Data Incident Management", "page": 1, "score": 31.47}],
  "latency_ms": 6115
}
```

The `title` filter must match the PDF title exactly. The sample documents are:

- `Guidance Note: Data Incident Management`
- `Guidance Note: Responsible Data Sharing with Donors`

A blocked question still returns HTTP 200, with `"blocked": true` and a refusal message. Cached answers return `sources: []`, because the cache stores only the answer text.

## Lessons learned

Problems that came up while building this. Each one took real debugging.

1. **Qdrant strict mode rejects filters on fields without an index.** Qdrant Cloud has `unindexed_filtering_retrieve=False`, so every field you filter on needs `create_payload_index` first. That is why cell 2 indexes `metadata.title` and `metadata.page_number`.
2. **Sparse-only search needs `sparse_embedding=`, not `embedding=`.** `QdrantVectorStore(..., retrieval_mode=RetrievalMode.SPARSE)` raises `'sparse_embedding' cannot be None` if you pass the BM25 model as `embedding`. The enum is `RetrievalMode.DENSE`, in capitals.
3. **Filters must reach both retrievers.** `EnsembleRetriever` is built per request in `hybrid_retrieve()`, so the same Qdrant filter goes to both the dense and the BM25 search. A retriever built once at import time cannot take a per-request filter.
4. **NeMo Guardrails' sync `rails.check()` hangs under FastAPI.** It creates a new event loop in each thread. FastAPI runs each request in a different worker thread, and NeMo's OpenAI client stays tied to the first loop, so the second request waits forever. `gaurdrails.py` runs every rail check on one event loop in a background thread, with `asyncio.run_coroutine_threadsafe`. `nest_asyncio` is only for Jupyter. Do not use it in the API.
5. **Forms and Swagger send `""` for empty fields.** An empty string is not "no value", so an `int` field rejects it. A `field_validator(mode="before")` turns `""` into `None`.
6. **`prompt | llm | parser` does not retrieve anything.** It only fills `{context}` and `{question}`. Retrieval has to run first, or be part of the chain as `{"context": retriever | format_docs, ...}`.
7. **Use `OPENAI_API_KEY` in capitals.** A lowercase `openai_api_key` in `.env` works on Windows, because Windows ignores the case of environment variable names, but fails on macOS and Linux.

## Tested with

Python 3.11.5, fastapi 0.168.3, uvicorn 0.58.0, qdrant-client 1.20.0, langchain-qdrant 1.1.0, langchain-openai 1.8.0, langchain-community 0.4.2, langchain-classic 1.0.8, fastembed 0.9.1, redisvl 0.35.0, nemoguardrails 0.25.0, SQLAlchemy 2.1.8, psycopg 3.3.10.
