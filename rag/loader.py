"""Step 1 - Loading: read the corpus files from disk.

Supported formats:
  * .pdf  -> read page by page with PyMuPDF (keeps the page number)
  * .md / .txt -> read as UTF-8 text, split into sections on Markdown headings
"""
from dataclasses import dataclass, field
from pathlib import Path
import re

import pymupdf

from . import config

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


@dataclass
class RawUnit:
    """A piece of raw text with its provenance (one PDF page or one Markdown section)."""
    text: str
    metadata: dict = field(default_factory=dict)


def _source_info(path: Path) -> dict:
    """Title and URL declared in sources.csv (kept next to the corpus files)."""
    csv = path.parent / "sources.csv"
    if csv.exists():
        for line in csv.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split(";")
            if parts and parts[0] == path.name:
                return {"title": parts[1].strip(), "url": parts[-1].strip()}
    return {"title": path.stem, "url": ""}


def _source_url(path: Path) -> str:
    return _source_info(path)["url"]


def load_pdf(path: Path) -> list[RawUnit]:
    """Return one RawUnit per PDF page, with the page number (1-based)."""
    units = []
    with pymupdf.open(path) as doc:
        title = _source_info(path)["title"]
        for page in doc:
            units.append(RawUnit(
                text=page.get_text("text"),
                metadata={"source": path.name, "title": title, "doc_type": "pdf",
                          "page": page.number + 1, "section": "", "url": _source_url(path)},
            ))
    return units


def load_markdown(path: Path) -> list[RawUnit]:
    """Return one RawUnit per Markdown section (heading = section name, no page numbers)."""
    text = path.read_text(encoding="utf-8")
    title_match = re.search(r"^# (.+)$", text, flags=re.M)
    title = title_match.group(1).strip() if title_match else path.stem
    units, current, buffer = [], "Introduction", []

    def flush():
        body = "\n".join(buffer).strip()
        if body:
            units.append(RawUnit(text=body, metadata={
                "source": path.name, "title": title, "doc_type": path.suffix[1:],
                "page": 0, "section": current, "url": _source_url(path)}))

    for line in text.splitlines():
        heading = re.match(r"^#{2,6} (.+)$", line)
        if heading:
            flush()
            current, buffer = heading.group(1).strip(), []
        elif not line.startswith("# ") and not line.startswith(">"):
            buffer.append(line)
    flush()
    return units


def load_documents(corpus_dir: Path = config.CORPUS_DIR) -> list[RawUnit]:
    """Load every supported file of the corpus directory (sorted for reproducibility)."""
    units: list[RawUnit] = []
    for path in sorted(corpus_dir.iterdir()):
        if path.suffix.lower() == ".pdf":
            units.extend(load_pdf(path))
        elif path.suffix.lower() in {".md", ".txt"}:
            units.extend(load_markdown(path))
    if not units:
        raise FileNotFoundError(f"No supported document found in {corpus_dir}")
    return units


def describe_corpus(corpus_dir: Path = config.CORPUS_DIR) -> list[dict]:
    """Summary of the corpus files (used by the UI and the ingestion log)."""
    rows = []
    for path in sorted(corpus_dir.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        if path.suffix.lower() == ".pdf":
            with pymupdf.open(path) as doc:
                size = f"{doc.page_count} pages"
        else:
            words = len(path.read_text(encoding="utf-8").split())
            size = f"{words} mots (~{round(words / 450)} pages)"
        rows.append({"document": path.name, "format": path.suffix[1:].upper(),
                     "taille": size, "Ko": round(path.stat().st_size / 1024),
                     "url": _source_url(path)})
    return rows
