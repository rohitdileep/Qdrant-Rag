from langchain_openai import ChatOpenAI 
from langchain_qdrant import QdrantVectorStore , RetrievalMode , FastEmbedSparse 
from qdrant_client import QdrantClient , models 
from langchain_community.embeddings import FastEmbedEmbeddings  
from dotenv import load_dotenv 
from langchain_classic.retrievers import EnsembleRetriever
import os , time , hashlib
from langchain_core.runnables import RunnableLambda
from fastembed import LateInteractionTextEmbedding
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from redisvl.extensions.cache.llm import SemanticCache
from redisvl.utils.vectorize import CustomTextVectorizer
from redisvl.query.filter import Tag




load_dotenv(override = True)
url = os.getenv("cluster_endpoint")
api_key = os.getenv("qdrant_api_key")
client = QdrantClient(url = url , api_key = api_key , timeout = 60 )
COLLECTION = "rag-learning-v1"



dense_embedding = FastEmbedEmbeddings(model_name = "BAAI/bge-base-en-v1.5")
sparse_embedding = FastEmbedSparse(model_name = "Qdrant/bm25")

dense_vectorstore = QdrantVectorStore(client = client , 
                                collection_name= COLLECTION , 
                                embedding = dense_embedding , 
                                retrieval_mode = RetrievalMode.DENSE ,
                                vector_name = "dense")

sparse_vectorstore =  QdrantVectorStore(client = client , 
                                        collection_name = COLLECTION , 
                                        sparse_embedding = sparse_embedding ,
                                        retrieval_mode = RetrievalMode.SPARSE ,
                                        sparse_vector_name = "sparse")

def hybrid_retrieve(question, qdrant_filter=None, k=20):
    """Dense + sparse search, both restricted by the same filter, fused by EnsembleRetriever.
    The filter runs inside Qdrant, so k results still come back from the matching points."""
    search_kwargs = {"k": k, "filter": qdrant_filter}
    ensemble = EnsembleRetriever(
        retrievers=[
            dense_vectorstore.as_retriever(search_kwargs=search_kwargs),
            sparse_vectorstore.as_retriever(search_kwargs=search_kwargs),
        ],
        weights=[0.6, 0.4],
        id_key="_id",   # de-duplicate by Qdrant point id
    )
    return ensemble.invoke(question)

colbert_model = LateInteractionTextEmbedding(model_name= "answerdotai/answerai-colbert-small-v1")




prompt = ChatPromptTemplate.from_template("""
Answer the question using only the provided context.

If the answer is not available in the context,
say that you do not have sufficient information.

Context:
{context}

Question:
{question}

Answer:
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

llm =  ChatOpenAI(model = "gpt-6-luna" , reasoning_effort="none")

def _match(key, value):
    # One value -> exact match; a list -> match any of them
    if isinstance(value, (list, tuple, set)):
        return models.FieldCondition(key=key, match=models.MatchAny(any=list(value)))
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def build_filter(title=None, document_title=None, page_from=None, page_to=None):
    """Build a Qdrant filter from metadata. Every condition given must hold (AND).
    Returns None when nothing is set, which means no filtering."""
    must = []
    if title:
        must.append(_match("metadata.title", title))
    if document_title:
        must.append(_match("metadata.document_title", document_title))
    if page_from is not None or page_to is not None:
        must.append(models.FieldCondition(
            key="metadata.page_number",
            range=models.Range(gte=page_from, lte=page_to),
        ))
    return models.Filter(must=must) if must else None


def colbert_rerank(question, qdrant_filter=None, candidate_k=20, final_k=5):

    # 1. Retrieve candidate documents (metadata filter applied in Qdrant)
    docs = hybrid_retrieve(question, qdrant_filter, k=candidate_k)[:candidate_k]

    if not docs:
        return []

    # 2. Query token embeddings
    query_embedding = next(colbert_model.query_embed(question))

    # 3. Document token embeddings
    doc_embeddings = list(colbert_model.embed([doc.page_content for doc in docs]))

    # 4 + 5. MaxSim score for each doc, stored in its metadata
    for doc, emb in zip(docs, doc_embeddings):
        doc.metadata["colbert_score"] = float((query_embedding @ emb.T).max(axis=1).sum())

    # 6. Sort by ColBERT score
    ranked_docs = sorted(docs, key=lambda d: d.metadata["colbert_score"], reverse=True)

    return ranked_docs[:final_k]


# Input: {"question": str, "filter": models.Filter | None}
reranking_retriever = RunnableLambda(
    lambda inputs: colbert_rerank(inputs["question"], inputs.get("filter"))
)

answer_chain = prompt | llm | StrOutputParser()

# def answer(question , qdrant_filter = None):
#     docs = colbert_rerank(question , qdrant_filter)
#     if not docs:
#         return "I don't have sufficient information to answer this"
#     return answer_chain.invoke({"context" : format_docs(docs) , "question" : question })




redis_url = (
    f"redis://{os.getenv('redis_username', 'default')}:{os.getenv('redis_password')}"
    f"@{os.getenv('redis_host')}:{os.getenv('redis_port')}"
)

cache = SemanticCache(
    name="rag_cache",
    redis_url=redis_url,
    vectorizer=CustomTextVectorizer(embed=dense_embedding.embed_query),
    distance_threshold=0.08,
    ttl=3600,
    refresh_ttl_on_hit=False,
    filterable_fields=[{"name": "filter_key", "type": "tag"}],
)


def filter_key(qdrant_filter) -> str:
    """No filter -> 'none'. Same filter -> same short key."""
    if qdrant_filter is None:
        return "none"
    return hashlib.md5(qdrant_filter.model_dump_json().encode()).hexdigest()[:16]


def cached_answer(question: str, qdrant_filter=None) -> str:
    key = filter_key(qdrant_filter)
    t = time.time()

    # 1. Look for a similar question already answered (same filter only)
    hits = cache.check(prompt=question, filter_expression=Tag("filter_key") == key, num_results=1)
    if hits:
        print(f"[CACHE HIT] {time.time() - t:.2f}s  (matched: {hits[0]['prompt']!r})")
        return hits[0]["response"]

    # 2. Miss: run the full RAG pipeline
    result = answer_chain.invoke(question, qdrant_filter)

    # 3. Save it; it expires after the TTL
    cache.store(prompt=question, response=result, filters={"filter_key": key})
    print(f"[GENERATED] {time.time() - t:.2f}s")
    return result


