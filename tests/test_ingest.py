"""Ingest/chunking tests: the contract later phases rely on, plus the edge cases from the brief."""
from pathlib import Path

from assistant import config
from assistant.ingest import extract_entities, load_corpus, parse_markdown

FIXTURES = Path(__file__).parent / "fixtures"


def test_corpus_chunks_by_section_with_metadata():
    chunks = load_corpus(config.DOCS_DIR)
    assert len(chunks) == 13  # 3 + 2 + 3 + 2 + 3 sections across the 5 docs
    for c in chunks:
        assert c.source and c.doc_title and c.section and c.text.strip()
    assert len({c.chunk_id for c in chunks}) == len(chunks)  # ids are unique


def test_title_gives_context_that_section_body_lacks():
    """The reason for the contextual header: the Root Cause body never names the pump."""
    root_cause = next(c for c in load_corpus(config.DOCS_DIR)
                      if c.section.startswith("Root Cause"))
    assert "P-104" not in root_cause.text
    assert "P-104" in root_cause.index_text
    assert root_cause.entities == ("INC-2026-041", "P-104")


def test_empty_and_whitespace_files_are_skipped_not_crashing():
    chunks = load_corpus(FIXTURES)
    assert {c.source for c in chunks} == {"no_headings.txt"}


def test_file_without_headings_falls_back_to_paragraphs():
    chunks = load_corpus(FIXTURES)
    assert [c.section for c in chunks] == ["Paragraph 1", "Paragraph 2"]
    assert chunks[0].doc_title == "no_headings"     # file stem as fallback title
    assert chunks[0].entities == ("CT-301",)         # entities fall back to the body


def test_missing_folder_returns_empty_corpus(tmp_path):
    assert load_corpus(tmp_path / "does_not_exist") == []


def test_byte_order_mark_does_not_hide_the_title(tmp_path):
    (tmp_path / "bom.md").write_bytes("﻿# Pump X-900\n\n## Notes\nRuns hot.\n".encode("utf-8"))
    [chunk] = load_corpus(tmp_path)
    assert chunk.doc_title == "Pump X-900"
    assert chunk.entities == ("X-900",)


def test_chunk_modes_change_granularity():
    assert len(load_corpus(config.DOCS_DIR, mode="doc")) == 5
    assert len(load_corpus(config.DOCS_DIR, mode="bullet")) > 13


def test_heading_only_document_is_dropped(tmp_path):
    (tmp_path / "title_only.md").write_text("# Just a title\n\n## Empty section\n", encoding="utf-8")
    assert load_corpus(tmp_path) == []


def test_entity_extraction_normalises_case_and_keeps_incident_ids_whole():
    assert extract_entities("see inc-2026-041 on p-104 and P-104") == ("INC-2026-041", "P-104")


def test_text_before_first_section_becomes_introduction():
    _, sections = parse_markdown("# T\nintro line\n## A\nbody", fallback_title="x")
    assert sections == [("Introduction", "intro line"), ("A", "body")]
