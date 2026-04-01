"""
Tests for query.py — retrieval, context formatting, chain construction,
and CLI argument parsing.
"""

from unittest.mock import MagicMock, patch

import pytest

from query import (
    retrieve_context,
    format_context,
    build_rag_chain,
    query_rag,
    parse_args,
    DEFAULT_MODEL,
    DEFAULT_TOP_K,
)
from ingest import create_chroma_collection, ingest_log_file


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def populated_collection(tmp_path):
    """Create a ChromaDB collection with a small synthetic log file."""
    log_content = (
        "Jun 14 15:16:01 combo sshd[19939]: authentication failure; user=root\n"
        "Jun 14 15:16:02 combo sshd[19940]: check pass; user unknown\n"
        "Jun 14 15:16:03 combo kernel: segfault at 0000003b\n"
        "Jun 14 15:16:04 combo crond[1234]: (root) CMD (/usr/bin/sar)\n"
        "Jun 14 15:16:05 combo sshd[19941]: accepted password for root\n"
    )
    log_file = tmp_path / "test.log"
    log_file.write_text(log_content)

    collection = create_chroma_collection(
        persist_dir=str(tmp_path / "chroma"),
        collection_name="test_query",
    )
    ingest_log_file(str(log_file), collection, chunk_size=20)
    return collection


# ---------------------------------------------------------------------------
# retrieve_context
# ---------------------------------------------------------------------------

class TestRetrieveContext:
    """Tests for ChromaDB retrieval."""

    def test_returns_list_of_dicts(self, populated_collection):
        results = retrieve_context(populated_collection, "SSH failure", top_k=2)
        assert isinstance(results, list)
        assert len(results) >= 1
        assert "document" in results[0]
        assert "metadata" in results[0]

    def test_metadata_has_expected_keys(self, populated_collection):
        results = retrieve_context(populated_collection, "segfault", top_k=1)
        meta = results[0]["metadata"]
        assert "start_time" in meta
        assert "end_time" in meta
        assert "processes_involved" in meta

    def test_top_k_limits_results(self, populated_collection):
        results = retrieve_context(populated_collection, "log", top_k=1)
        assert len(results) == 1

    def test_document_contains_log_text(self, populated_collection):
        results = retrieve_context(populated_collection, "authentication failure", top_k=1)
        assert "authentication failure" in results[0]["document"]


# ---------------------------------------------------------------------------
# format_context
# ---------------------------------------------------------------------------

class TestFormatContext:
    """Tests for context formatting."""

    def test_empty_results(self):
        output = format_context([])
        assert "No relevant log entries found" in output

    def test_single_chunk_formatting(self):
        results = [{
            "document": "Jun 14 15:16:01 combo sshd[19939]: auth failure",
            "metadata": {
                "start_time": "Jun 14 15:16:01",
                "end_time": "Jun 14 15:16:01",
                "processes_involved": "sshd",
            },
        }]
        output = format_context(results)
        assert "[Chunk 1]" in output
        assert "Jun 14 15:16:01" in output
        assert "sshd" in output
        assert "auth failure" in output

    def test_multiple_chunks_numbered(self):
        results = [
            {
                "document": "line1",
                "metadata": {"start_time": "t1", "end_time": "t2", "processes_involved": "a"},
            },
            {
                "document": "line2",
                "metadata": {"start_time": "t3", "end_time": "t4", "processes_involved": "b"},
            },
        ]
        output = format_context(results)
        assert "[Chunk 1]" in output
        assert "[Chunk 2]" in output

    def test_includes_time_range(self):
        results = [{
            "document": "log data",
            "metadata": {
                "start_time": "Jun 14 15:00:00",
                "end_time": "Jun 14 15:05:00",
                "processes_involved": "kernel",
            },
        }]
        output = format_context(results)
        assert "Jun 14 15:00:00" in output
        assert "Jun 14 15:05:00" in output


# ---------------------------------------------------------------------------
# build_rag_chain
# ---------------------------------------------------------------------------

class TestBuildRagChain:
    """Tests for LangChain chain construction (mocked LLM)."""

    @patch("query.ChatOllama")
    def test_creates_chain(self, mock_ollama):
        mock_ollama.return_value = MagicMock()
        chain = build_rag_chain("test-model")
        assert chain is not None
        mock_ollama.assert_called_once_with(model="test-model", temperature=0)

    @patch("query.ChatOllama")
    def test_default_model(self, mock_ollama):
        mock_ollama.return_value = MagicMock()
        build_rag_chain()
        mock_ollama.assert_called_once_with(model=DEFAULT_MODEL, temperature=0)


# ---------------------------------------------------------------------------
# query_rag (end-to-end with mocked LLM)
# ---------------------------------------------------------------------------

class TestQueryRag:
    """End-to-end test with real retrieval but mocked LLM."""

    def test_returns_answer_string(self, populated_collection):
        # Mock the chain to return a fixed answer
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "SSH failed due to authentication failure at Jun 14 15:16:01"

        answer = query_rag(
            "Why did SSH fail?",
            populated_collection,
            mock_chain,
            top_k=3,
        )

        assert isinstance(answer, str)
        assert "SSH failed" in answer

    def test_chain_receives_context_and_question(self, populated_collection):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "answer"

        query_rag("test question", populated_collection, mock_chain, top_k=1)

        # Verify the chain was called with context and question keys
        call_args = mock_chain.invoke.call_args[0][0]
        assert "context" in call_args
        assert "question" in call_args
        assert call_args["question"] == "test question"
        # Context should contain actual log data from retrieval
        assert len(call_args["context"]) > 0


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

class TestParseArgs:
    """Tests for CLI argument parsing."""

    def test_question_required(self):
        args = parse_args(["What happened?"])
        assert args.question == "What happened?"

    def test_defaults(self):
        args = parse_args(["test question"])
        assert args.top_k == DEFAULT_TOP_K
        assert args.model == DEFAULT_MODEL

    def test_custom_top_k(self):
        args = parse_args(["--top-k", "10", "test question"])
        assert args.top_k == 10

    def test_custom_model(self):
        args = parse_args(["--model", "mistral", "test question"])
        assert args.model == "mistral"

    def test_all_flags(self):
        args = parse_args(["--top-k", "3", "--model", "phi3", "Why the crash?"])
        assert args.top_k == 3
        assert args.model == "phi3"
        assert args.question == "Why the crash?"
