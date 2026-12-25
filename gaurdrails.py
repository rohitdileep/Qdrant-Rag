import asyncio
import threading
import time
from pathlib import Path

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus
from redisvl.query.filter import Tag

from qdrant_rag import answer_chain, cache, colbert_rerank, filter_key, format_docs

REFUSAL = "Sorry, I can only answer questions about the provided documents."
NO_INFO = "I don't have sufficient information to answer this."

# Load config/ next to this file, so it works from any folder
rails = LLMRails(RailsConfig.from_path(str(Path(__file__).parent / "config")))

# FastAPI runs each request in a different worker thread. NeMo's sync rails.check() would
# create a new event loop per thread, and its OpenAI client then hangs on the second request.
# So every rail check runs on this one event loop, which lives in its own background thread.
_rails_loop = asyncio.new_event_loop()
threading.Thread(target=_rails_loop.run_forever, daemon=True).start()


def check_rail(role: str, content: str):
    job = asyncio.run_coroutine_threadsafe(
        rails.check_async([{"role": role, "content": content}]), _rails_loop
    )
    return job.result(timeout=60)


def guarded_answer(question: str, qdrant_filter=None) -> dict:
    start = time.time()
    key = filter_key(qdrant_filter)
    result = {"question": question, "answer": REFUSAL, "blocked": False,
              "cache_hit": False, "sources": []}

    def done():
        result["latency_ms"] = int((time.time() - start) * 1000)
        return result

    # 1. Input rail: check the question
    check_in = check_rail("user", question)
    if check_in.status == RailStatus.BLOCKED:
        result["blocked"] = True
        return done()

    # 2. Semantic cache (only safe answers are ever stored)
    hits = cache.check(prompt=question, filter_expression=Tag("filter_key") == key, num_results=1)
    if hits:
        result.update(answer=hits[0]["response"], cache_hit=True)
        return done()

    # 3. RAG
    docs = colbert_rerank(question, qdrant_filter)
    if not docs:                      # filter matched nothing: skip the LLM
        result["answer"] = NO_INFO
        return done()
    answer = answer_chain.invoke({"context": format_docs(docs), "question": question})
    result["sources"] = [{"title": d.metadata.get("title"),
                          "page": d.metadata.get("page_number"),
                          "score": round(d.metadata.get("colbert_score", 0), 2)} for d in docs]

    # 4. Output rail: check the answer
    check_out = check_rail("assistant", answer)
    if check_out.status == RailStatus.BLOCKED:
        result["blocked"] = True
    else:
        result["answer"] = answer
        cache.store(prompt=question, response=answer, filters={"filter_key": key})
    return done()
