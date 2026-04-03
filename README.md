# Syslog-RAG

A fully local RAG (Retrieval-Augmented Generation) pipeline for troubleshooting Linux system failures using syslog data. Parses BSD/RFC 3164 syslog files, embeds log chunks into a vector store, and uses a local LLM to answer natural-language questions grounded in the log evidence.

## How It Works

1. **Ingest** — `ingest.py` parses syslog lines with a regex, groups them into 20-line chunks, extracts temporal and process metadata, and stores embedded chunks in ChromaDB.
2. **Query** — `query.py` retrieves the most relevant chunks via semantic search and feeds them to a local Ollama LLM (via LangChain) to generate a troubleshooting answer.

No data leaves your machine — embedding, storage, and inference all run locally.

## Tech Stack

- **Embedding model**: [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) (via sentence-transformers)
- **Vector store**: [ChromaDB](https://www.trychroma.com/) with cosine similarity
- **LLM**: [Ollama](https://ollama.com/) (default: `llama3`)
- **Orchestration**: [LangChain](https://www.langchain.com/)

## Setup

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running with a model pulled (e.g. `ollama pull llama3`)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Prepare Log Data

Place a BSD/RFC 3164 syslog file (e.g. `Linux.log` from the [Loghub](https://github.com/logpai/loghub) dataset) in the project root.

## Usage

### Ingest Logs

```bash
python ingest.py
```

Reads `Linux.log`, chunks it, embeds the chunks, and stores them in `./chroma_db/`.

### Query Logs

```bash
python query.py "Why did SSH authentication fail?"
python query.py --top-k 10 --model mistral "What caused the segfault?"
```

Options:
- `--top-k N` — number of log chunks to retrieve (default: 5)
- `--model NAME` — Ollama model to use (default: `llama3`)

## Testing

```bash
python -m pytest test_ingest.py test_query.py -v
```

## Project Structure

```
ingest.py          # Syslog parsing, chunking, metadata extraction, ChromaDB ingestion
query.py           # Semantic retrieval and LLM-powered query pipeline
test_ingest.py     # Tests for ingestion pipeline
test_query.py      # Tests for query pipeline
requirements.txt   # Python dependencies
Linux.log          # Sample syslog file (not committed)
chroma_db/         # ChromaDB persistent storage (not committed)
```
