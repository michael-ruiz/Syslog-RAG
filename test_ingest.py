"""
Tests for ingest.py — syslog parsing, chunking, metadata extraction,
and ChromaDB integration.
"""

import os
import shutil
import tempfile

import pytest

from ingest import (
    parse_log_line,
    chunk_log_lines,
    extract_chunk_metadata,
    create_chroma_collection,
    ingest_log_file,
)


# ---------------------------------------------------------------------------
# parse_log_line
# ---------------------------------------------------------------------------

class TestParseLogLine:
    """Tests for the syslog line parser."""

    def test_standard_line_with_pid(self):
        line = "Jun 14 15:16:01 combo sshd[19939]: authentication failure; logname= uid=0"
        result = parse_log_line(line)
        assert result is not None
        assert result["timestamp"] == "Jun 14 15:16:01"
        assert result["hostname"] == "combo"
        assert result["process"] == "sshd"
        assert result["pid"] == "19939"
        assert "authentication failure" in result["message"]

    def test_line_without_pid(self):
        line = "Jun  9 06:06:20 combo kernel: klogd 1.4.1, log source = /proc/kmsg started."
        result = parse_log_line(line)
        assert result is not None
        assert result["timestamp"] == "Jun  9 06:06:20"
        assert result["process"] == "kernel"
        assert result["pid"] is None
        assert "klogd" in result["message"]

    def test_process_with_subsystem(self):
        line = "Jun 14 15:16:01 combo sshd(pam_unix)[19939]: check pass; user unknown"
        result = parse_log_line(line)
        assert result is not None
        assert result["process"] == "sshd(pam_unix)"
        assert result["pid"] == "19939"

    def test_process_with_slash(self):
        line = "Jun 30 23:59:59 combo postfix/qmgr[12345]: D3F4E: from=<user@ex.com>, size=1234"
        result = parse_log_line(line)
        assert result is not None
        assert result["process"] == "postfix/qmgr"
        assert result["pid"] == "12345"

    def test_single_digit_day_with_leading_space(self):
        line = "Jul  1 00:01:23 combo kernel: Out of memory"
        result = parse_log_line(line)
        assert result is not None
        assert result["timestamp"] == "Jul  1 00:01:23"

    def test_empty_string_returns_none(self):
        assert parse_log_line("") is None

    def test_whitespace_only_returns_none(self):
        assert parse_log_line("   \t  ") is None

    def test_garbage_line_returns_none(self):
        assert parse_log_line("this is not a syslog line") is None

    def test_leading_trailing_whitespace_stripped(self):
        line = "  Jun 14 15:16:01 combo kernel: test message  \n"
        result = parse_log_line(line)
        assert result is not None
        assert result["process"] == "kernel"


# ---------------------------------------------------------------------------
# chunk_log_lines
# ---------------------------------------------------------------------------

class TestChunkLogLines:
    """Tests for the line-count-based chunking function."""

    def test_exact_multiple(self):
        lines = [f"line {i}" for i in range(40)]
        chunks = chunk_log_lines(lines, chunk_size=20)
        assert len(chunks) == 2
        assert len(chunks[0]) == 20
        assert len(chunks[1]) == 20

    def test_remainder_chunk(self):
        lines = [f"line {i}" for i in range(25)]
        chunks = chunk_log_lines(lines, chunk_size=20)
        assert len(chunks) == 2
        assert len(chunks[0]) == 20
        assert len(chunks[1]) == 5

    def test_fewer_than_chunk_size(self):
        lines = [f"line {i}" for i in range(5)]
        chunks = chunk_log_lines(lines, chunk_size=20)
        assert len(chunks) == 1
        assert len(chunks[0]) == 5

    def test_empty_input(self):
        chunks = chunk_log_lines([], chunk_size=20)
        assert chunks == []

    def test_chunk_size_one(self):
        lines = ["a", "b", "c"]
        chunks = chunk_log_lines(lines, chunk_size=1)
        assert len(chunks) == 3
        assert chunks[0] == ["a"]

    def test_preserves_line_order(self):
        lines = [f"line {i}" for i in range(10)]
        chunks = chunk_log_lines(lines, chunk_size=3)
        # Flatten and verify order is preserved
        flat = [line for chunk in chunks for line in chunk]
        assert flat == lines


# ---------------------------------------------------------------------------
# extract_chunk_metadata
# ---------------------------------------------------------------------------

class TestExtractChunkMetadata:
    """Tests for metadata extraction from a chunk of log lines."""

    def test_basic_metadata(self):
        chunk = [
            "Jun 14 15:16:01 combo sshd[19939]: auth failure",
            "Jun 14 15:16:02 combo kernel: something happened",
            "Jun 14 15:16:05 combo sshd[19940]: accepted password",
        ]
        meta = extract_chunk_metadata(chunk)
        assert meta["start_time"] == "Jun 14 15:16:01"
        assert meta["end_time"] == "Jun 14 15:16:05"
        assert meta["processes_involved"] == ["kernel", "sshd"]

    def test_single_line_chunk(self):
        chunk = ["Jun 14 15:16:01 combo sshd[19939]: auth failure"]
        meta = extract_chunk_metadata(chunk)
        assert meta["start_time"] == "Jun 14 15:16:01"
        assert meta["end_time"] == "Jun 14 15:16:01"
        assert meta["processes_involved"] == ["sshd"]

    def test_unparseable_lines_skipped(self):
        chunk = [
            "Jun 14 15:16:01 combo sshd[19939]: auth failure",
            "--- this line is not valid syslog ---",
            "Jun 14 15:16:05 combo kernel: recovered",
        ]
        meta = extract_chunk_metadata(chunk)
        assert meta["start_time"] == "Jun 14 15:16:01"
        assert meta["end_time"] == "Jun 14 15:16:05"
        assert meta["processes_involved"] == ["kernel", "sshd"]

    def test_all_unparseable_lines(self):
        chunk = ["garbage line 1", "garbage line 2"]
        meta = extract_chunk_metadata(chunk)
        assert meta["start_time"] == ""
        assert meta["end_time"] == ""
        assert meta["processes_involved"] == []

    def test_empty_chunk(self):
        meta = extract_chunk_metadata([])
        assert meta["start_time"] == ""
        assert meta["end_time"] == ""
        assert meta["processes_involved"] == []

    def test_processes_are_deduplicated(self):
        chunk = [
            "Jun 14 15:16:01 combo sshd[100]: msg1",
            "Jun 14 15:16:02 combo sshd[200]: msg2",
            "Jun 14 15:16:03 combo sshd[300]: msg3",
        ]
        meta = extract_chunk_metadata(chunk)
        assert meta["processes_involved"] == ["sshd"]

    def test_processes_are_sorted(self):
        chunk = [
            "Jun 14 15:16:01 combo kernel: msg1",
            "Jun 14 15:16:02 combo crond[100]: msg2",
            "Jun 14 15:16:03 combo sshd[200]: msg3",
        ]
        meta = extract_chunk_metadata(chunk)
        assert meta["processes_involved"] == ["crond", "kernel", "sshd"]


# ---------------------------------------------------------------------------
# ChromaDB integration (uses a temp directory, no GPU/model needed for setup)
# ---------------------------------------------------------------------------

class TestCreateChromaCollection:
    """Tests for ChromaDB collection initialization."""

    def test_creates_collection(self, tmp_path):
        collection = create_chroma_collection(
            persist_dir=str(tmp_path / "chroma_test"),
            collection_name="test_collection",
        )
        assert collection is not None
        assert collection.name == "test_collection"
        assert collection.count() == 0

    def test_get_or_create_is_idempotent(self, tmp_path):
        persist = str(tmp_path / "chroma_test")
        c1 = create_chroma_collection(persist_dir=persist, collection_name="test_col")
        c2 = create_chroma_collection(persist_dir=persist, collection_name="test_col")
        assert c1.name == c2.name


# ---------------------------------------------------------------------------
# ingest_log_file (end-to-end with a small synthetic log file)
# ---------------------------------------------------------------------------

class TestIngestLogFile:
    """End-to-end tests for the ingestion pipeline."""

    @pytest.fixture()
    def sample_log(self, tmp_path):
        """Create a small synthetic syslog file with 5 lines."""
        log_content = (
            "Jun 14 15:16:01 combo sshd[19939]: authentication failure; user=root\n"
            "Jun 14 15:16:02 combo sshd[19940]: check pass; user unknown\n"
            "Jun 14 15:16:03 combo kernel: segfault at 0000003b\n"
            "Jun 14 15:16:04 combo crond[1234]: (root) CMD (/usr/bin/sar)\n"
            "Jun 14 15:16:05 combo sshd[19941]: accepted password for root\n"
        )
        log_file = tmp_path / "test.log"
        log_file.write_text(log_content)
        return str(log_file)

    @pytest.fixture()
    def collection(self, tmp_path):
        """Create a fresh ChromaDB collection in a temp directory."""
        return create_chroma_collection(
            persist_dir=str(tmp_path / "chroma_e2e"),
            collection_name="e2e_test",
        )

    def test_ingests_correct_number_of_chunks(self, sample_log, collection):
        # 5 lines with chunk_size=20 → 1 chunk
        count = ingest_log_file(sample_log, collection, chunk_size=20)
        assert count == 1
        assert collection.count() == 1

    def test_small_chunk_size(self, sample_log, collection):
        # 5 lines with chunk_size=2 → 3 chunks (2, 2, 1)
        count = ingest_log_file(sample_log, collection, chunk_size=2)
        assert count == 3
        assert collection.count() == 3

    def test_metadata_attached(self, sample_log, collection):
        ingest_log_file(sample_log, collection, chunk_size=20)
        result = collection.get(include=["metadatas"])
        meta = result["metadatas"][0]
        assert meta["start_time"] == "Jun 14 15:16:01"
        assert meta["end_time"] == "Jun 14 15:16:05"
        # processes_involved is a comma-separated string
        procs = meta["processes_involved"].split(",")
        assert "sshd" in procs
        assert "kernel" in procs
        assert "crond" in procs

    def test_document_text_contains_log_lines(self, sample_log, collection):
        ingest_log_file(sample_log, collection, chunk_size=20)
        result = collection.get(include=["documents"])
        doc = result["documents"][0]
        assert "authentication failure" in doc
        assert "segfault" in doc

    def test_deterministic_ids(self, sample_log, collection):
        ingest_log_file(sample_log, collection, chunk_size=2)
        result = collection.get()
        ids = sorted(result["ids"])
        assert ids == ["test.log::chunk_0000", "test.log::chunk_0001", "test.log::chunk_0002"]

    def test_semantic_query_returns_results(self, sample_log, collection):
        ingest_log_file(sample_log, collection, chunk_size=20)
        results = collection.query(query_texts=["SSH login"], n_results=1)
        assert len(results["documents"][0]) == 1
        assert len(results["metadatas"][0]) == 1
