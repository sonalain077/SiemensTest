"""Load documents and split them into chunks that keep source + section metadata.

Design in one paragraph: chunks follow the document's own markdown structure (one chunk per
section) instead of fixed-size windows, so each chunk is a coherent unit and each citation names
a real section. Every chunk carries the document title, because many sections never repeat
what equipment they are about (see `Chunk.index_text`).
"""
from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from . import config

log = logging.getLogger(__name__)

_ENTITY_RE = re.compile(config.ENTITY_PATTERN, re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str               # "<source>#<n>": unique and the same on every run
    source: str                 # file name, shown in citations
    doc_title: str              # H1 title, or the file stem if the file has none
    section: str                # section heading, or "Paragraph N" for unstructured files
    text: str                   # section body only: the evidence we quote
    entities: tuple[str, ...]   # IDs the *document* is about (from its title)

    @property
    def index_text(self) -> str:
        """What retrieval matches against: title + section heading + body.

        Why: the body of INC-2026-041 "Root Cause & Contributing Factors" never says "P-104" or
        "trip". Indexing the body alone would make it unfindable for "What caused the P-104 trip?".
        The title supplies the missing context. Only `text` is ever quoted as evidence.
        """
        return f"{self.doc_title}\n{self.section}\n{self.text}"

    @property
    def citation(self) -> str:
        return f"{self.source} § {self.section}"


def extract_entities(text: str) -> tuple[str, ...]:
    """Unique IDs in order of first appearance, upper-cased so 'p-104' == 'P-104'."""
    return tuple(dict.fromkeys(m.upper() for m in _ENTITY_RE.findall(text)))


def parse_markdown(raw: str, fallback_title: str) -> tuple[str, list[tuple[str, str]]]:
    """Split one document into (title, [(section_name, body), ...]).

    - The first H1 becomes the title. Any other heading starts a new section.
    - Text before the first section heading becomes the section "Introduction".
    - A file with no section headings falls back to blank-line paragraphs, so plain .txt
      notes still get usable chunks.
    - Sections with an empty body are dropped: there is nothing in them to retrieve or quote.
    """
    title: str | None = None
    sections: list[tuple[str, list[str]]] = []
    name, lines = "Introduction", []
    has_sections = False

    for line in raw.splitlines():
        heading = _HEADING_RE.match(line)
        if heading and len(heading.group(1)) == 1 and title is None:
            title = heading.group(2)
        elif heading:
            sections.append((name, lines))
            name, lines = heading.group(2), []
            has_sections = True
        else:
            lines.append(line)
    sections.append((name, lines))

    if not has_sections:
        body = "\n".join(lines)
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        return title or fallback_title, [(f"Paragraph {i}", p) for i, p in enumerate(paragraphs, 1)]

    bodies = [(n, "\n".join(ls).strip()) for n, ls in sections]
    return title or fallback_title, [(n, b) for n, b in bodies if b]


def _split_items(body: str) -> list[str]:
    """One string per list item; wrapped lines are joined to the item above them."""
    items: list[str] = []
    for line in body.splitlines():
        if not line.strip():
            continue
        if _LIST_ITEM_RE.match(line) or not items:
            items.append(line.strip())
        else:
            items[-1] += " " + line.strip()
    return items


def make_chunks(source: str, title: str, sections: list[tuple[str, str]],
                mode: str = config.CHUNK_MODE) -> list[Chunk]:
    """Turn parsed sections into Chunk objects at the requested granularity."""
    # Entities come from the title: it states what the document is ABOUT, while the body may
    # mention other equipment in passing. Files without a usable title fall back to the body.
    entities = extract_entities(title) or extract_entities(" ".join(b for _, b in sections))

    if mode == "section":
        pieces = sections
    elif mode == "doc":
        pieces = [("Full document", "\n\n".join(f"{n}\n{b}" for n, b in sections))]
    elif mode == "bullet":
        pieces = [(n, item) for n, b in sections for item in _split_items(b)]
    else:
        raise ValueError(f"Unknown CHUNK_MODE {mode!r}; use 'section', 'doc' or 'bullet'")

    return [Chunk(f"{source}#{i}", source, title, n, b, entities)
            for i, (n, b) in enumerate(pieces)]


def load_corpus(docs_dir: Path | str = config.DOCS_DIR,
                mode: str = config.CHUNK_MODE) -> list[Chunk]:
    """Load every supported file in `docs_dir` and chunk it.

    Never raises on bad data: a missing folder, an unreadable file or an empty file is logged
    and skipped, so one bad file can't take the whole assistant down.
    """
    docs_dir = Path(docs_dir)
    if not docs_dir.is_dir():
        log.warning("Docs folder not found: %s (corpus is empty)", docs_dir)
        return []

    chunks: list[Chunk] = []
    for path in sorted(docs_dir.iterdir()):  # sorted, so chunk order is the same on every run
        if not path.is_file() or path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
            continue
        try:
            # utf-8-sig removes the byte-order mark Windows editors often add; without this the
            # first line reads "﻿# Title" and the H1 is silently missed.
            raw = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            log.warning("Skipping unreadable file %s: %s", path.name, exc)
            continue
        if not raw.strip():
            log.warning("Skipping empty file: %s", path.name)
            continue

        title, sections = parse_markdown(raw, fallback_title=path.stem)
        if not sections:
            log.warning("Skipping %s: no content beyond the title", path.name)
            continue
        chunks.extend(make_chunks(path.name, title, sections, mode))
    return chunks


def _main() -> None:
    parser = argparse.ArgumentParser(description="Print the chunk table for a docs folder.")
    parser.add_argument("docs_dir", nargs="?", default=config.DOCS_DIR)
    parser.add_argument("--mode", default=config.CHUNK_MODE, choices=["section", "doc", "bullet"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="WARNING: %(message)s")

    chunks = load_corpus(args.docs_dir, args.mode)
    print(f"{len(chunks)} chunks (mode={args.mode})\n")
    print(f"{'chunk_id':<40} {'entities':<24} {'words':>5}  section")
    print("-" * 100)
    for c in chunks:
        print(f"{c.chunk_id:<40} {','.join(c.entities):<24} {len(c.text.split()):>5}  {c.section}")


if __name__ == "__main__":
    _main()
