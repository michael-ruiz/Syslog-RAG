"""
query.py — RAG Query Pipeline for Syslog Troubleshooting

Retrieves relevant syslog chunks from ChromaDB and uses a local Ollama LLM
to generate troubleshooting answers grounded in the log data.

Usage:
    python query.py "Why did SSH fail around Jan 23?"
    python query.py --top-k 10 --model mistral "What caused the segfault?"
"""

import argparse
import sys

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from ingest import create_chroma_collection


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "llama3"
DEFAULT_TOP_K = 5

# System prompt: instructs the LLM to act as a syslog troubleshooting expert
# and ground its answers strictly in the retrieved log context.
SYSTEM_PROMPT = (
    "You are a Linux system administrator analyzing syslog entries to "
    "troubleshoot failures.\n"
    "Use ONLY the provided log context to answer. If the logs don't contain "
    "relevant information, say so.\n"
    "Cite specific timestamps and processes from the logs when possible."
)

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "--- Log Context ---\n{context}\n\n--- Question ---\n{question}"),
])


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve_context(collection, query: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """
    Query ChromaDB for the most relevant syslog chunks.

    Args:
        collection: A chromadb.Collection with embedded syslog chunks.
        query:      The user's natural-language question.
        top_k:      Number of chunks to retrieve.

    Returns:
        A list of dicts, each with keys {document, metadata}, ordered by
        relevance (most relevant first).
    """
    results = collection.query(
        query_texts=[query],
        n_results=top_k,
    )

    # Unpack ChromaDB's nested list structure into a flat list of results
    context_chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        context_chunks.append({"document": doc, "metadata": meta})

    return context_chunks


# ---------------------------------------------------------------------------
# Context Formatting
# ---------------------------------------------------------------------------

def format_context(results: list[dict]) -> str:
    """
    Format retrieved chunks into a structured text block for the LLM prompt.

    Each chunk is presented with its time range and involved processes,
    followed by the raw log lines. This gives the LLM both structured
    metadata and raw evidence to reason over.

    Args:
        results: List of dicts from retrieve_context().

    Returns:
        A formatted string ready to be inserted into the prompt template.
    """
    if not results:
        return "(No relevant log entries found)"

    sections = []
    for i, result in enumerate(results, 1):
        meta = result["metadata"]
        header = (
            f"[Chunk {i}] "
            f"Time: {meta.get('start_time', '?')} -> {meta.get('end_time', '?')} | "
            f"Processes: {meta.get('processes_involved', 'unknown')}"
        )
        sections.append(f"{header}\n{result['document']}")

    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# Chain Construction
# ---------------------------------------------------------------------------

def build_rag_chain(model_name: str = DEFAULT_MODEL):
    """
    Build a LangChain chain: prompt template -> ChatOllama -> string output.

    The chain expects two input variables: 'context' and 'question'.

    Args:
        model_name: The Ollama model to use (e.g. "llama3", "mistral").

    Returns:
        A LangChain runnable chain.
    """
    llm = ChatOllama(
        model=model_name,
        temperature=0,  # deterministic for troubleshooting
    )

    # Pipe: prompt template -> LLM -> extract string content
    chain = RAG_PROMPT | llm | StrOutputParser()
    return chain


# ---------------------------------------------------------------------------
# Query Orchestrator
# ---------------------------------------------------------------------------

def query_rag(
    question: str,
    collection,
    chain,
    top_k: int = DEFAULT_TOP_K,
) -> str:
    """
    End-to-end RAG query: retrieve relevant chunks, format them, and invoke
    the LLM chain to generate an answer.

    Args:
        question:   The user's natural-language question.
        collection: A chromadb.Collection with embedded syslog chunks.
        chain:      A LangChain runnable (from build_rag_chain).
        top_k:      Number of chunks to retrieve.

    Returns:
        The LLM's generated answer as a string.
    """
    # Step 1: Retrieve relevant chunks from ChromaDB
    results = retrieve_context(collection, question, top_k)

    # Step 2: Format chunks into a context block
    context = format_context(results)

    # Step 3: Invoke the LLM chain
    answer = chain.invoke({"context": context, "question": question})

    return answer


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Query syslog data using RAG with a local Ollama LLM.",
    )
    parser.add_argument(
        "question",
        help="Natural-language question about the ingested syslog data.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of log chunks to retrieve (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model name (default: {DEFAULT_MODEL}).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()

    # Connect to the existing ChromaDB collection
    print(f"Connecting to ChromaDB collection...")
    collection = create_chroma_collection()
    print(f"  Collection contains {collection.count()} documents")

    # Build the LLM chain
    print(f"Using Ollama model: {args.model}")
    chain = build_rag_chain(args.model)

    # Run the query
    print(f"\nRetrieving top {args.top_k} chunks for: \"{args.question}\"\n")
    answer = query_rag(args.question, collection, chain, args.top_k)

    print("=" * 60)
    print(answer)
    print("=" * 60)
