"""
ingest.py — Syslog Ingestion Pipeline for RAG

Parses standard Linux syslog files (BSD/RFC 3164 format), groups log entries
into fixed-line-count chunks, extracts temporal and process metadata, and
stores the embedded chunks in a local ChromaDB collection using the
BAAI/bge-base-en-v1.5 sentence-transformer model.
"""

import re
import os
import sys
from typing import Optional

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Regex for BSD/RFC 3164 syslog lines:
#   "Jun 14 15:16:01 combo sshd[19939]: authentication failure ..."
#   "Jun  9 06:06:20 combo kernel: klogd 1.4.1 ..."
#
# Groups: (1) timestamp, (2) hostname, (3) process name, (4) optional PID,
#         (5) message body.
# The process group uses a non-greedy match so that the optional [PID] block
# is not swallowed into the process name.
SYSLOG_PATTERN = re.compile(
    r"^(\w+\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})"  # (1) timestamp
    r"\s+(\S+)"                                 # (2) hostname
    r"\s+(\S+?)"                                # (3) process name (non-greedy)
    r"(?:\[(\d+)\])?"                           # (4) optional PID in brackets
    r":\s+"                                     # colon + space separator
    r"(.*)$"                                    # (5) message
)

# Number of log lines per chunk
DEFAULT_CHUNK_SIZE = 20

# Sentence-transformer model for embedding log text
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# ChromaDB storage defaults
DEFAULT_PERSIST_DIR = "./chroma_db"
DEFAULT_COLLECTION_NAME = "syslog_chunks"


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_log_line(line: str) -> Optional[dict]:
    """
    Parse a single syslog line into its structured components.

    Args:
        line: A raw syslog line string.

    Returns:
        A dict with keys {timestamp, hostname, process, pid, message},
        or None if the line does not match the expected syslog format.
        The 'process' field is already stripped of any PID bracket
        (e.g. "sshd" not "sshd[1234]").
    """
    line = line.strip()
    if not line:
        return None

    match = SYSLOG_PATTERN.match(line)
    if not match:
        return None

    return {
        "timestamp": match.group(1),   # e.g. "Jun 14 15:16:01"
        "hostname": match.group(2),    # e.g. "combo"
        "process": match.group(3),     # e.g. "sshd", "postfix/qmgr"
        "pid": match.group(4),         # e.g. "19939" or None
        "message": match.group(5),     # the rest of the line
    }


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_log_lines(lines: list[str], chunk_size: int = DEFAULT_CHUNK_SIZE) -> list[list[str]]:
    """
    Split a list of raw log lines into fixed-size groups.

    This is a line-count-based chunking strategy (NOT character-count).
    The final chunk may contain fewer than chunk_size lines.

    Args:
        lines:      List of raw log line strings.
        chunk_size: Number of lines per chunk (default 20).

    Returns:
        A list of chunks, where each chunk is a list of raw line strings.
    """
    return [lines[i : i + chunk_size] for i in range(0, len(lines), chunk_size)]


# ---------------------------------------------------------------------------
# Metadata Extraction
# ---------------------------------------------------------------------------

def extract_chunk_metadata(chunk: list[str]) -> dict:
    """
    Extract aggregated metadata from a chunk of log lines.

    Parses every line in the chunk and collects:
      - start_time:         Timestamp of the first parseable line.
      - end_time:           Timestamp of the last parseable line.
      - processes_involved: Sorted, unique list of process names found in
                            the chunk (PIDs already stripped by parse_log_line).

    Lines that do not match the syslog format are silently skipped — they
    remain in the chunk text for embedding context but do not contribute
    to the metadata.

    Args:
        chunk: A list of raw log line strings (one chunk).

    Returns:
        A dict with keys {start_time, end_time, processes_involved}.
        If no lines are parseable, start_time and end_time will be empty
        strings and processes_involved will be an empty list.
    """
    start_time = None
    end_time = None
    processes: set[str] = set()

    for line in chunk:
        parsed = parse_log_line(line)
        if parsed is None:
            continue

        # First parseable line sets the start time
        if start_time is None:
            start_time = parsed["timestamp"]

        # Always update end time — last parseable line wins
        end_time = parsed["timestamp"]

        # Collect unique process names
        processes.add(parsed["process"])

    return {
        "start_time": start_time or "",
        "end_time": end_time or "",
        "processes_involved": sorted(processes),  # sorted for determinism
    }


# ---------------------------------------------------------------------------
# ChromaDB Setup
# ---------------------------------------------------------------------------

def create_chroma_collection(
    persist_dir: str = DEFAULT_PERSIST_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
):
    """
    Initialize a persistent ChromaDB client and collection with BGE embeddings.

    Uses the BAAI/bge-base-en-v1.5 model via ChromaDB's built-in
    SentenceTransformerEmbeddingFunction.  The collection is configured
    with cosine similarity (BGE embeddings are L2-normalized).

    On first run the model (~440 MB) will be downloaded and cached locally.

    Args:
        persist_dir:     Directory for ChromaDB's persistent storage.
        collection_name: Name of the collection to create or connect to.

    Returns:
        A chromadb.Collection ready for .add() and .query() calls.
    """
    # Wrap the sentence-transformer model in ChromaDB's embedding interface
    embedding_fn = SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    # Create a persistent client (data survives process restarts)
    client = chromadb.PersistentClient(path=persist_dir)

    # Get or create the collection with cosine distance
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    return collection


# ---------------------------------------------------------------------------
# Ingestion Orchestrator
# ---------------------------------------------------------------------------

def ingest_log_file(
    file_path: str,
    collection,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> int:
    """
    End-to-end ingestion: read a syslog file, chunk it, extract metadata,
    embed, and store everything in the given ChromaDB collection.

    Each chunk becomes one document in the collection.  The raw text of the
    chunk (all lines joined by newlines) is stored as the document body and
    used for embedding.  Extracted metadata (start_time, end_time,
    processes_involved) is attached as searchable ChromaDB metadata.

    Note: ChromaDB metadata values must be scalars (str, int, float, bool).
    The processes_involved list is serialized to a comma-separated string.

    Args:
        file_path:  Path to the syslog file.
        collection: A chromadb.Collection to insert documents into.
        chunk_size: Number of log lines per chunk (default 20).

    Returns:
        The number of chunks ingested.
    """
    # --- Read and clean lines ---
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        lines = [line.rstrip("\n") for line in f]

    # Drop blank lines so they don't waste chunk slots
    lines = [line for line in lines if line.strip()]
    print(f"  Read {len(lines)} non-empty lines from {file_path}")

    # --- Chunk ---
    chunks = chunk_log_lines(lines, chunk_size)
    print(f"  Created {len(chunks)} chunks of up to {chunk_size} lines each")

    # --- Prepare batch data for ChromaDB ---
    documents = []
    metadatas = []
    ids = []

    for i, chunk in enumerate(chunks):
        # Join all lines into a single string for embedding
        document_text = "\n".join(chunk)

        # Extract temporal and process metadata
        metadata = extract_chunk_metadata(chunk)

        # ChromaDB cannot store list values in metadata — serialize to CSV
        metadata["processes_involved"] = ",".join(metadata["processes_involved"])

        # Deterministic ID: file path + chunk index
        chunk_id = f"{os.path.basename(file_path)}::chunk_{i:04d}"

        documents.append(document_text)
        metadatas.append(metadata)
        ids.append(chunk_id)

    # --- Insert into ChromaDB (single batch) ---
    # ChromaDB auto-computes embeddings via the collection's embedding function
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids,
    )

    print(f"  Stored {len(documents)} chunks in collection '{collection.name}'")
    return len(documents)


# ---------------------------------------------------------------------------
# Main — test ingestion on a sample log file
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    LOG_FILE = "Linux.log"

    # Check that the log file exists
    if not os.path.exists(LOG_FILE):
        print(f"Error: '{LOG_FILE}' not found in {os.getcwd()}")
        print("Download it from the Loghub dataset and place it in the project root.")
        sys.exit(1)

    # --- Initialize ChromaDB ---
    print("Initializing ChromaDB collection...")
    print(f"  Embedding model: {EMBEDDING_MODEL}")
    print(f"  Persist directory: {DEFAULT_PERSIST_DIR}")
    collection = create_chroma_collection()

    # --- Run ingestion ---
    print(f"\nIngesting '{LOG_FILE}'...")
    num_chunks = ingest_log_file(LOG_FILE, collection)

    # --- Verification ---
    print(f"\nIngestion complete.")
    print(f"  Total documents in collection: {collection.count()}")

    # Run a sample semantic query to verify embeddings work
    sample_query = "authentication failure SSH"
    results = collection.query(
        query_texts=[sample_query],
        n_results=3,
    )

    print(f"\n--- Sample Query: '{sample_query}' ---")
    for i, (doc, meta) in enumerate(
        zip(results["documents"][0], results["metadatas"][0])
    ):
        print(f"\nResult {i + 1}:")
        print(f"  Time range : {meta['start_time']} -> {meta['end_time']}")
        print(f"  Processes  : {meta['processes_involved']}")
        # Show first 200 chars of the chunk as a preview
        preview = doc[:200].replace("\n", " | ")
        print(f"  Preview    : {preview}...")
