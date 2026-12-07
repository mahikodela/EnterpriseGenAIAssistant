"""Document parsers for Markdown, HTML, PDF, DOCX, and plain text files."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Callable

import yaml
from bs4 import BeautifulSoup, Tag
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from markdown_it import MarkdownIt
from pypdf import PdfReader

from src.schemas import ParsedSection

logger = logging.getLogger(__name__)

_MD_PARSER = MarkdownIt("commonmark").enable("table")

_FRONTMATTER_RE = re.compile(r"\A\ufeff?---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_SHORTCODE_RE = re.compile(r"\{\{[<%](.*?)[>%]\}\}", re.DOTALL)
_SHORTCODE_ATTR_RE = re.compile(
    r'(?:title|summary|header|caption|label|name)\s*=\s*"([^"]+)"'
)
_REF_DEF_RE = re.compile(r"^\s*\[[^\]]+\]:\s+\S+.*$", re.MULTILINE)
_REF_LINK_RE = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
_AUTOLINK_RE = re.compile(r"<https?://[^>]+>")
_FENCE_RE = re.compile(r"(```.*?```|~~~.*?~~~)", re.DOTALL)


def extract_frontmatter(text: str) -> tuple[dict[str, object], str]:
    """Extract leading YAML front matter and return (metadata, body_text)."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text

    raw_yaml = match.group(1)
    body = text[match.end() :]
    try:
        parsed = yaml.safe_load(raw_yaml)
    except yaml.YAMLError:
        return {}, body

    if isinstance(parsed, dict):
        return {str(k): v for k, v in parsed.items()}, body
    return {}, body


def _replace_shortcode(match: re.Match[str]) -> str:
    inner = match.group(1).strip()
    if inner.startswith("/"):
        return ""
    attr_values = [
        val.strip()
        for val in _SHORTCODE_ATTR_RE.findall(inner)
        if val.strip()
    ]
    if attr_values:
        return "\n" + " — ".join(attr_values) + "\n"
    return ""


def _strip_inline_links(text: str) -> str:
    """Strip inline Markdown link/image URLs in O(N) time, keeping label text."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        is_image = text[i] == "!" and i + 1 < n and text[i + 1] == "["
        if is_image or text[i] == "[":
            bracket_start = i + 2 if is_image else i + 1
            bracket_end = text.find("]", bracket_start)
            if (
                bracket_end != -1
                and bracket_end + 1 < n
                and text[bracket_end + 1] == "("
                and "\n" not in text[bracket_start:bracket_end]
            ):
                depth = 1
                j = bracket_end + 2
                while j < n and depth > 0 and text[j] != "\n":
                    if text[j] == "(":
                        depth += 1
                    elif text[j] == ")":
                        depth -= 1
                    j += 1
                if depth == 0:
                    label = text[bracket_start:bracket_end]
                    if is_image:
                        label = label.strip()
                    out.append(label)
                    i = j
                    continue
        out.append(text[i])
        i += 1
    return "".join(out)


def clean_markdown_text(text: str) -> str:
    """Strip Hugo shortcodes and link URLs while preserving readable text and tables."""
    without_shortcodes = _SHORTCODE_RE.sub(_replace_shortcode, text)

    # Protect fenced code blocks while normalizing links outside code blocks.
    parts = _FENCE_RE.split(without_shortcodes)
    cleaned_parts: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            cleaned_parts.append(part)
            continue
        segment = _REF_DEF_RE.sub("", part)
        segment = _strip_inline_links(segment)
        segment = _REF_LINK_RE.sub(lambda m: m.group(1), segment)
        segment = _AUTOLINK_RE.sub("", segment)
        cleaned_parts.append(segment)

    cleaned = "".join(cleaned_parts)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _normalize_heading_path(
    doc_title: str, stack: list[tuple[int, str]]
) -> list[str]:
    path: list[str] = [doc_title]
    for _, heading_text in stack:
        cleaned = heading_text.strip()
        if not cleaned:
            continue
        if len(path) == 1 and cleaned.casefold() == doc_title.casefold():
            continue
        path.append(cleaned)
    return path


def parse_markdown(path: Path) -> list[ParsedSection]:
    """Parse a Markdown file into heading-scoped sections."""
    raw = path.read_text(encoding="utf-8")
    meta, without_frontmatter = extract_frontmatter(raw)
    cleaned = clean_markdown_text(without_frontmatter)
    if not cleaned:
        return []

    fm_title = meta.get("title")
    doc_title = (
        str(fm_title).strip()
        if isinstance(fm_title, str) and fm_title.strip()
        else path.stem
    )

    lines = cleaned.splitlines()
    tokens = _MD_PARSER.parse(cleaned)

    headings: list[tuple[int, int, int, str]] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.type == "heading_open" and tok.map is not None:
            level = int(tok.tag[1:])
            heading_text = ""
            if idx + 1 < len(tokens) and tokens[idx + 1].type == "inline":
                heading_text = tokens[idx + 1].content.strip()
            if not heading_text:
                heading_text = re.sub(r"^#+\s*", "", lines[tok.map[0]]).strip()
            headings.append((tok.map[0], tok.map[1], level, heading_text))
        idx += 1

    if fm_title is None and headings and headings[0][2] == 1 and headings[0][3]:
        doc_title = headings[0][3]

    sections: list[ParsedSection] = []
    stack: list[tuple[int, str]] = []

    if not headings:
        sections.append(
            ParsedSection(
                title=doc_title,
                heading_path=[doc_title],
                text=cleaned,
                page=None,
            )
        )
        return sections

    first_heading_line = headings[0][0]
    if first_heading_line > 0:
        preamble = "\n".join(lines[:first_heading_line]).strip()
        if preamble:
            sections.append(
                ParsedSection(
                    title=doc_title,
                    heading_path=[doc_title],
                    text=preamble,
                    page=None,
                )
            )

    for h_idx, (_, h_end, level, heading_text) in enumerate(headings):
        stack = [(lvl, txt) for (lvl, txt) in stack if lvl < level]
        if heading_text:
            stack.append((level, heading_text))

        next_start = headings[h_idx + 1][0] if h_idx + 1 < len(headings) else len(lines)
        body = "\n".join(lines[h_end:next_start]).strip()
        if not body:
            continue

        sections.append(
            ParsedSection(
                title=doc_title,
                heading_path=_normalize_heading_path(doc_title, stack),
                text=body,
                page=None,
            )
        )

    return sections


def _table_rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    if col_count == 0:
        return ""
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, separator, *body])


def parse_html(path: Path) -> list[ParsedSection]:
    """Parse an HTML file into heading-scoped sections."""
    raw = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(raw, "html.parser")
    for tag_name in ("script", "style", "noscript", "nav", "footer", "aside"):
        for tag in soup.find_all(tag_name):
            tag.decompose()

    title_tag = soup.find("title")
    h1_tag = soup.find("h1")
    doc_title = (
        title_tag.get_text(" ", strip=True)
        if title_tag and title_tag.get_text(strip=True)
        else h1_tag.get_text(" ", strip=True)
        if h1_tag and h1_tag.get_text(strip=True)
        else path.stem
    )

    root: Tag = soup.body if soup.body is not None else soup
    block_tags = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "pre", "blockquote", "li", "table")

    sections: list[ParsedSection] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        text = "\n\n".join(part for part in buffer if part).strip()
        buffer.clear()
        if text:
            sections.append(
                ParsedSection(
                    title=doc_title,
                    heading_path=_normalize_heading_path(doc_title, stack),
                    text=text,
                    page=None,
                )
            )

    for element in root.find_all(block_tags):
        if element.find_parent("table") is not None and element.name != "table":
            continue
        if element.name and element.name.startswith("h") and len(element.name) == 2:
            flush()
            level = int(element.name[1])
            heading_text = element.get_text(" ", strip=True)
            stack = [(lvl, txt) for (lvl, txt) in stack if lvl < level]
            if heading_text:
                stack.append((level, heading_text))
        elif element.name == "table":
            rows: list[list[str]] = []
            for tr in element.find_all("tr"):
                cells = [
                    " ".join(cell.get_text(" ", strip=True).split())
                    for cell in tr.find_all(["th", "td"])
                ]
                if cells:
                    rows.append(cells)
            md_table = _table_rows_to_markdown(rows)
            if md_table:
                buffer.append(md_table)
        else:
            txt = element.get_text(" ", strip=True)
            if txt:
                buffer.append(txt)

    flush()
    return sections


def parse_pdf(path: Path) -> list[ParsedSection]:
    """Parse a PDF file page by page, preserving 1-based page numbers."""
    reader = PdfReader(str(path))
    meta_title = None
    if reader.metadata and getattr(reader.metadata, "title", None):
        meta_title = str(reader.metadata.title).strip()
    doc_title = meta_title if meta_title else path.stem

    sections: list[ParsedSection] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = re.sub(r"\n{3,}", "\n\n", raw_text).strip()
        if not cleaned:
            continue
        sections.append(
            ParsedSection(
                title=doc_title,
                heading_path=[doc_title, f"Page {page_num}"],
                text=cleaned,
                page=page_num,
            )
        )
    return sections


def parse_docx(path: Path) -> list[ParsedSection]:
    """Parse a DOCX document into heading-scoped sections."""
    doc = DocxDocument(str(path))
    core_title = (doc.core_properties.title or "").strip()
    doc_title = core_title if core_title else path.stem

    sections: list[ParsedSection] = []
    stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        text = "\n\n".join(part for part in buffer if part).strip()
        buffer.clear()
        if text:
            sections.append(
                ParsedSection(
                    title=doc_title,
                    heading_path=_normalize_heading_path(doc_title, stack),
                    text=text,
                    page=None,
                )
            )

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = para.style.name if para.style and para.style.name else ""
            if style_name == "Title" and not core_title:
                doc_title = text
                continue
            if style_name.startswith("Heading"):
                flush()
                suffix = style_name.removeprefix("Heading").strip()
                level = int(suffix) if suffix.isdigit() else 1
                if level == 1 and not core_title and doc_title == path.stem:
                    doc_title = text
                stack = [(lvl, txt) for (lvl, txt) in stack if lvl < level]
                stack.append((level, text))
            else:
                buffer.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            rows = [
                [" ".join(cell.text.split()) for cell in row.cells]
                for row in table.rows
            ]
            md_table = _table_rows_to_markdown(rows)
            if md_table:
                buffer.append(md_table)

    flush()
    return sections


def parse_txt(path: Path) -> list[ParsedSection]:
    """Parse a plain-text file into a single section."""
    raw = path.read_text(encoding="utf-8")
    if "\x00" in raw:
        raise ValueError(f"Binary NUL bytes detected in text file: {path}")
    cleaned = re.sub(r"\n{3,}", "\n\n", raw).strip()
    if not cleaned:
        return []
    doc_title = path.stem
    return [
        ParsedSection(
            title=doc_title,
            heading_path=[doc_title],
            text=cleaned,
            page=None,
        )
    ]


PARSERS: dict[str, Callable[[Path], list[ParsedSection]]] = {
    ".md": parse_markdown,
    ".html": parse_html,
    ".htm": parse_html,
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".txt": parse_txt,
}


def parse_file(path: Path) -> list[ParsedSection]:
    """Dispatch parsing by file extension; log and skip unsupported/unreadable files."""
    ext = path.suffix.lower()
    parser = PARSERS.get(ext)
    if parser is None:
        logger.warning("Skipping unsupported file extension %s: %s", ext or "<none>", path)
        return []

    try:
        return parser(path)
    except Exception as exc:  # noqa: BLE001 — requirement: never crash on unreadable files
        logger.warning("Skipping unreadable file %s: %s", path, exc)
        return []
