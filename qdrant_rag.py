from langchain_openai import ChatOpenAI 
from langchain_qdrant import QdrantVectorStore , RetrievalMode , FastEmbedSparse 
from qdrant_client import QdrantClient , models 
from langchain_community.embeddings import FastEmbedEmbeddings  
from dotenv import load_dotenv 
from langchain_classic.retrievers import EnsembleRetriever
import os 
from langchain_core.runnables import RunnableLambda , RunnablePassthrough
from fastembed import LateInteractionTextEmbedding
import numpy as np
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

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

dense_retriever = dense_vectorstore.as_retriever(search_kwargs = {"k": 20})

sparse_retriever = sparse_vectorstore.as_retriever(search_kwargs = {"k": 20})

ensemble_retriever = EnsembleRetriever(
    retrievers= [dense_retriever ,  sparse_retriever ] ,
    weights = [0.6 , 0.4] ,
    id_key = "_id"
)

colbert = LateInteractionTextEmbedding(model_name= "answerdotai/answerai-colbert-small-v1")

def colbert_rerank(question , candidate_k = 20 , final_k = 5):
    docs = ensemble_retriever.invoke(question)[:candidate_k] 
    if not docs:
        return []

    query_embeddings = next(colbert.query_embed(question))
    texts = [doc.page_content for doc in docs ]
    doc_embeddings = list(colbert.embed(texts))
    scores = []
    for doc_embedding in doc_embeddings:
        similarity_matrix = np.matmul(query_embeddings , doc_embedding.T)
        maxsim_score = similarity_matrix.max(axis = 1).sum()
        scores.append(float(maxsim_score))
    for doc , score in zip(docs , scores):
        doc.metadata['colbert_score'] = score
    ranked_score = sorted(docs , key = lambda doc : doc.metadata['colbert_score'] , reverse = True)
    return ranked_score[:final_k]

reranking_retriever =  RunnableLambda(colbert_rerank)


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

def answer(question : str):
    rag_chain =  ({ "context" : reranking_retriever | format_docs  , "question" : RunnablePassthrough() } |
                   prompt | llm | StrOutputParser()) 
    response =  rag_chain.invoke(question)
    return response