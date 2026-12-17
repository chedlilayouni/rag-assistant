"""Step 2 - Parsing & preprocessing: clean the extracted text.

Problems observed on the extracted PDF text (see scripts/inspect_pipeline.py):
  * typographic ligatures ("ﬁ", "ﬂ") that break word matching   -> Unicode NFKC
  * words hyphenated across lines ("down-\\nstream")             -> de-hyphenation
  * hard line breaks inside paragraphs                          -> line joining
  * arXiv side stamp and isolated page numbers                  -> removed
  * the bibliography (pages of references) pollutes retrieval   -> pages dropped
Markdown files (Wikipedia extracts) only need whitespace normalisation.
"""
import re
import unicodedata

from .loader import RawUnit

ARXIV_STAMP = re.compile(r"arXiv:\d{4}\.\d{4,5}v\d+\s*\[[\w.]+\]\s*\d{1,2}\s\w{3}\s\d{4}")


def clean_text(text: str) -> str:
    """Normalise a raw extracted text (generic rules, safe for every format)."""
    text = unicodedata.normalize("NFKC", text)          # ﬁ -> fi, non-breaking spaces...
    text = ARXIV_STAMP.sub(" ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate line breaks
    text = re.sub(r"^\s*\d{1,3}\s*$", "", text, flags=re.M)  # lone page numbers
    text = re.sub(r"[ \t]+", " ", text)
    # a single newline inside a paragraph becomes a space, blank lines are kept
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


BIBLIO_START = re.compile(r"^\s*(References|Bibliography)\s*$", re.M)
BIBLIO_END = re.compile(r"^\s*(Appendix|Appendices)\b", re.M)


def remove_bibliography(units: list[RawUnit]) -> tuple[list[RawUnit], list[str]]:
    """In PDFs, drop the text between the 'References' heading and the next
    'Appendix/Appendices' heading (or the end of the document). Works on raw page
    text, before newlines are joined, because headings are alone on their line."""
    kept, dropped, in_biblio, current_src = [], [], False, None
    for unit in units:
        meta = unit.metadata
        if meta["source"] != current_src:
            current_src, in_biblio = meta["source"], False
        if meta["doc_type"] != "pdf":
            kept.append(unit)
            continue
        text = unit.text
        if not in_biblio and (m := BIBLIO_START.search(text)):
            in_biblio, text = True, text[:m.start()]
            dropped.append(f'p.{meta["page"]} (fin)')
        elif in_biblio:
            if m := BIBLIO_END.search(text):
                in_biblio, text = False, text[m.start():]
                dropped.append(f'p.{meta["page"]} (début)')
            else:
                dropped.append(f'p.{meta["page"]}')
                continue
        kept.append(RawUnit(text=text, metadata=meta))
    return kept, dropped


def preprocess(units: list[RawUnit], min_chars: int = 80) -> tuple[list[RawUnit], dict]:
    """Remove bibliographies, clean every unit, drop empty units. Returns (units, report)."""
    report = {"input_units": len(units), "dropped_empty": 0,
              "chars_before": sum(len(u.text) for u in units), "chars_after": 0}
    units, report["dropped_bibliography"] = remove_bibliography(units)
    cleaned = []
    for unit in units:
        text = clean_text(unit.text)
        if len(text) < min_chars:
            report["dropped_empty"] += 1
            continue
        report["chars_after"] += len(text)
        cleaned.append(RawUnit(text=text, metadata=dict(unit.metadata)))
    report["output_units"] = len(cleaned)
    return cleaned, report
