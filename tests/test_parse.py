"""Unit tests for src/ingest/parse.py."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from pypdf import PdfWriter

from src.ingest.parse import parse_file


def test_parse_markdown_strips_frontmatter_shortcodes_and_urls(tmp_path: Path) -> None:
    md_path = tmp_path / "policy.md"
    md_path.write_text(
        "\n".join(
            [
                "---",
                "title: Travel and Expense Policy",
                "description: Internal guide",
                "---",
                "",
                '{{% alert title="Important Rule" color="info" %}}',
                "Always submit receipts via the [Expense Portal](https://example.com/expenses) within 30 days.",
                "{{% /alert %}}",
                "",
                "## Lodging Limits",
                "",
                "Hotel stays are capped at 250 USD per night. See [Finance FAQ](https://example.com/faq) for details.",
                "",
                "| Region | Cap USD |",
                "| --- | ---: |",
                "| Domestic | 250 |",
                "| International | 320 |",
                "",
                "### Exceptions",
                "",
                "```bash",
                "# Not a markdown heading",
                "echo ok",
                "```",
            ]
        ),
        encoding="utf-8",
    )

    sections = parse_file(md_path)
    assert len(sections) == 3

    assert sections[0].title == "Travel and Expense Policy"
    assert sections[0].heading_path == ["Travel and Expense Policy"]
    assert "description: Internal guide" not in sections[0].text
    assert "{{%" not in sections[0].text
    assert "Important Rule" in sections[0].text
    assert "Expense Portal" in sections[0].text
    assert "https://example.com/expenses" not in sections[0].text

    assert sections[1].heading_path == ["Travel and Expense Policy", "Lodging Limits"]
    assert "Finance FAQ" in sections[1].text
    assert "https://example.com/faq" not in sections[1].text
    assert "| Domestic | 250 |" in sections[1].text
    assert "| International | 320 |" in sections[1].text

    assert sections[2].heading_path == [
        "Travel and Expense Policy",
        "Lodging Limits",
        "Exceptions",
    ]
    assert "# Not a markdown heading" in sections[2].text


def test_parse_html_and_txt(tmp_path: Path) -> None:
    html_path = tmp_path / "guide.html"
    html_path.write_text(
        """
        <html>
          <head><title>Onboarding Guide</title><script>alert(1)</script></head>
          <body>
            <nav>Skip nav</nav>
            <h1>Welcome</h1>
            <p>Read the handbook carefully on your first day.</p>
            <h2>Checklist</h2>
            <table>
              <tr><th>Task</th><th>Owner</th></tr>
              <tr><td>Laptop</td><td>IT</td></tr>
            </table>
          </body>
        </html>
        """,
        encoding="utf-8",
    )
    html_sections = parse_file(html_path)
    assert len(html_sections) == 2
    assert html_sections[0].title == "Onboarding Guide"
    assert html_sections[0].heading_path == ["Onboarding Guide", "Welcome"]
    assert "Skip nav" not in html_sections[0].text
    assert "alert(1)" not in html_sections[0].text
    assert html_sections[1].heading_path == ["Onboarding Guide", "Welcome", "Checklist"]
    assert "| Laptop | IT |" in html_sections[1].text

    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Plain text policy document content.", encoding="utf-8")
    txt_sections = parse_file(txt_path)
    assert len(txt_sections) == 1
    assert txt_sections[0].title == "notes"
    assert txt_sections[0].page is None


def test_parse_docx_and_pdf_fallback(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    docx_path = tmp_path / "handbook.docx"
    doc = DocxDocument()
    doc.core_properties.title = "Engineering Standards"
    doc.add_heading("Code Review", level=1)
    doc.add_paragraph("Every merge request requires at least one reviewer.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Stage"
    table.cell(0, 1).text = "Owner"
    table.cell(1, 0).text = "Review"
    table.cell(1, 1).text = "Maintainer"
    doc.save(str(docx_path))

    docx_sections = parse_file(docx_path)
    assert len(docx_sections) == 1
    assert docx_sections[0].title == "Engineering Standards"
    assert docx_sections[0].heading_path == ["Engineering Standards", "Code Review"]
    assert "| Review | Maintainer |" in docx_sections[0].text

    # Empty valid PDF created via PdfWriter -> returns empty list without crash
    pdf_path = tmp_path / "empty.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf_path.open("wb") as handle:
        writer.write(handle)
    assert parse_file(pdf_path) == []

    # Unsupported and corrupt files log warning and never crash
    bad_ext = tmp_path / "archive.zip"
    bad_ext.write_bytes(b"PK\x03\x04")
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a pdf")

    with caplog.at_level(logging.WARNING):
        assert parse_file(bad_ext) == []
        assert parse_file(corrupt_pdf) == []
    assert "Skipping unsupported" in caplog.text
    assert "Skipping unreadable" in caplog.text
