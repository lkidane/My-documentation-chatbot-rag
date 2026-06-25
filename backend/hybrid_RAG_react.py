import os
from typing import Any, Dict

from dotenv import load_dotenv

from langchain.agents.agent import AgentExecutor
from langchain.agents import create_react_agent

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage
from langchain_core.prompts import PromptTemplate

from langchain_pinecone import PineconeVectorStore
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever


load_dotenv()

# ======================================
# ✅ EMBEDDING + VECTOR STORE
# ======================================
embeddings = HuggingFaceEmbeddings(
    model_name="nomic-ai/nomic-embed-text-v1"
)

vectorstore = PineconeVectorStore(
    index_name="langchain-doc-index",
    embedding=embeddings
)

# ======================================
# ✅ LLM (Ollama)
# ======================================
model = ChatOllama(
    model="mymodel",
    temperature=0
)

# ======================================
# ✅ GLOBAL CONTEXT STORAGE
# ======================================
LAST_RETRIEVED_DOCS = []


# ======================================
# ✅ HELPER FUNCTIONS
# ======================================
def is_useful(doc):
    """Filter out navigation / noisy docs."""
    text = doc.page_content.lower()

    
    bad_patterns = [
            "buy tickets",
            "advertisement",
        ]


    return not any(p in text for p in bad_patterns)


def score_doc(doc, query):
    """Simple keyword match scoring."""
    content = doc.page_content.lower()
    query_terms = query.lower().split()
    return sum(term in content for term in query_terms)


# ======================================
# ✅ HYBRID RETRIEVAL TOOL
# ======================================
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Hybrid RAG: semantic + keyword + filtering + reranking."""

    global LAST_RETRIEVED_DOCS

    # -----------------------------
    # ✅ Semantic retriever
    # -----------------------------
    vector_retriever = vectorstore.as_retriever(
        search_kwargs={"k": 2}
    )

    # -----------------------------
    # ✅ Prepare BM25 base docs
    # -----------------------------
    docs_for_bm25 = vectorstore.similarity_search("", k=100)

    bm25_retriever = BM25Retriever.from_documents(docs_for_bm25)
    bm25_retriever.k = 2

    # -----------------------------
    # ✅ Hybrid ensemble
    # -----------------------------
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5]
    )

    retrieved_docs = hybrid_retriever.invoke(query)
    
    if not retrieved_docs:
        print("⚠️ No docs found, retrying with broader search...")

        retrieved_docs = vectorstore.similarity_search(query, k=8)


    # -----------------------------
    # ✅ Deduplicate
    # -----------------------------
    seen = set()
    unique_docs = []

    for doc in retrieved_docs:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            unique_docs.append(doc)

    retrieved_docs = unique_docs

    # -----------------------------
    # ✅ Filter bad docs
    # -----------------------------
    retrieved_docs = [doc for doc in retrieved_docs if is_useful(doc)]

    # -----------------------------
    # ✅ Rerank docs
    # -----------------------------
    retrieved_docs = sorted(
        retrieved_docs,
        key=lambda d: score_doc(d, query),
        reverse=True
    )

    # -----------------------------
    # ✅ Keep top N
    # -----------------------------
    retrieved_docs = retrieved_docs[:4]

    # -----------------------------
    # ✅ Save globally
    # -----------------------------
    LAST_RETRIEVED_DOCS = retrieved_docs

    # -----------------------------
    # ✅ Serialize for LLM
    # -----------------------------
    MAX_CHARS = 1000

    serialized = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown')}\n"
        f"Content: {doc.page_content[:MAX_CHARS]}"
        for doc in retrieved_docs
    )

    return serialized, retrieved_docs


# ======================================
# ✅ MAIN RAG PIPELINE
# ======================================
def run_llm(query: str) -> Dict[str, Any]:

    prompt = PromptTemplate.from_template("""
    You are a strict RAG assistant.

    You MUST:
    - Use the retrieval tool BEFORE answering
    - ONLY answer using retrieved context
    - NEVER answer from your own knowledge
    - If context is empty, say: "No relevant information found"

    Format:

    Question: {input}
    Thought: think step-by-step
    Action: one of {tool_names}
    Action Input: the input
    Observation: result
    ... repeat if needed ...
    Thought: I now know the answer
    Final Answer: answer ONLY from context + sources

    Tools:
    {tools}

    {agent_scratchpad}
    """)

    # ✅ Create agent
    agent = create_react_agent(
        model,
        tools=[retrieve_context],
        prompt=prompt
    )

    # ✅ Executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=[retrieve_context],
        verbose=True,
        handle_parsing_errors=True
    )

    # ✅ Run query
    response = agent_executor.invoke({
        "input": query
    })

    answer = response["output"]

    # ✅ Extract context
    # context_docs = []
    # for step in response.get("intermediate_steps", []):
    #     tool_message = step[1]

    #     if isinstance(tool_message, ToolMessage) and hasattr(tool_message, "artifact"):
    #         if isinstance(tool_message.artifact, list):
    #             context_docs.extend(tool_message.artifact)

    # # fallback if empty
    # if not context_docs:
    #     context_docs = LAST_RETRIEVED_DOCS
    context_docs = LAST_RETRIEVED_DOCS

    return {
        "answer": answer,
        "context": context_docs
    }


# ======================================
# ✅ RUN SCRIPT
# ======================================
if __name__ == "__main__":

    result = run_llm("What is Retrieval Augmented Generation? in langchain")

    print("\n✅ ANSWER:\n")
    print(result["answer"])

    print("\n✅ CONTEXT:\n")
    for i, doc in enumerate(result["context"], 1):
        print(f"\n--- Document {i} ---")
        print(doc.page_content[:300])