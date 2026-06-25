import os
from typing import Dict

from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_chroma import Chroma

load_dotenv()

# ======================================
# ✅ EMBEDDINGS + VECTOR STORE
# ======================================
embeddings = HuggingFaceEmbeddings(
    model_name="nomic-ai/nomic-embed-text-v1"
)


vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

# vectorstore = PineconeVectorStore(
#     index_name="langchain-doc-index",
#     embedding=embeddings
# )

# ======================================
# ✅ LLM
# ======================================
model = ChatOllama(
    model="mymodel",
    temperature=0
)

# ======================================
# ✅ FILTER FUNCTION (IMPROVED)
# ======================================
def is_useful(doc):
    text = doc.page_content.strip().lower()

    junk_patterns = [
       
        "buy tickets",          
        
        "advertisement"
     
    ]

    if any(p in text for p in junk_patterns):
        return False

    if len(text) < 120:
        return False

    return True


# ======================================
# ✅ RANKING FUNCTION (IMPROVED)
# ======================================
def score_doc(doc, query):
    content = doc.page_content.lower()
    query_terms = query.lower().split()

    score = 0
    for term in query_terms:
        score += content.count(term) * 2

    # boost exact phrase match
    if query.lower() in content:
        score += 10

    return score


# ======================================
# ✅ HYBRID RETRIEVAL
# ======================================
def retrieve_context(query: str):

    # ✅ Query expansion (boost recall)
    expanded_query = f"{query} meaning explanation definition"

    # ✅ Semantic retriever
    vector_retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # ✅ Query-based BM25 (CRITICAL FIX)
    docs_for_bm25 = vectorstore.similarity_search(expanded_query, k=40)

    bm25_retriever = BM25Retriever.from_documents(docs_for_bm25)
    bm25_retriever.k = 3

    # ✅ Hybrid ensemble
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5]
    )

    retrieved_docs = hybrid_retriever.invoke(expanded_query)

    # ✅ fallback
    if not retrieved_docs:
        retrieved_docs = vectorstore.similarity_search(expanded_query, k=10)

    # ✅ clean formatting
    for doc in retrieved_docs:
        doc.page_content = doc.page_content.replace("\n", " ").strip()

    # ✅ deduplicate
    seen = set()
    unique_docs = []

    for doc in retrieved_docs:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            unique_docs.append(doc)

    retrieved_docs = unique_docs

    # ✅ filter junk
    retrieved_docs = [doc for doc in retrieved_docs if is_useful(doc)]

    # ✅ rerank
    retrieved_docs = sorted(
        retrieved_docs,
        key=lambda d: score_doc(d, query),
        reverse=True
    )

    # ✅ final top docs
    retrieved_docs = retrieved_docs[:4]

    # ✅ serialize
    MAX_CHARS = 1000
    context_text = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown')}\n"
        f"Content: {doc.page_content[:MAX_CHARS]}"
        for doc in retrieved_docs
    )

    return context_text, retrieved_docs


# ======================================
# ✅ MAIN RAG FUNCTION (NO AGENT)
# ======================================
def run_llm(query: str) -> Dict:

    context_text, docs = retrieve_context(query)

    if not docs:
        return {
            "answer": "No relevant information found.",
            "context": []
        }

    prompt = f"""
You are a strict RAG assistant.

Use ONLY the context below to answer.
Do NOT use your own knowledge.

If the answer is not in the context, say:
"No relevant information found."

---------------------
CONTEXT:
{context_text}
---------------------

QUESTION:
{query}

ANSWER (with sources):
"""

    response = model.invoke(prompt)

    return {
        "answer": response.content,
        "context": docs
    }


# ======================================
# ✅ RUN
# ======================================
if __name__ == "__main__":

    result = run_llm("What is LangChain?")

    print("\n✅ ANSWER:\n")
    print(result["answer"])

    print("\n✅ CONTEXT:\n")
    for i, doc in enumerate(result["context"], 1):
        print(f"\n--- Document {i} ---")
        print(doc.page_content[:300])