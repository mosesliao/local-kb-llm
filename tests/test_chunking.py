from langchain_core.documents import Document

from kb.chunking import Section, split_markdown, split_sections

MARKDOWN = """---
rbic:
  # a YAML comment, not a heading
  sensitivity: public
---
Preamble text.

# Handbook
Welcome.

```python
# not a heading
x = 1
```

## Payroll ##
Pay day is the 25th.
~~~
### also not a heading
~~~
#hashtag is not a heading
####### seven hashes is not a heading
"""


def test_markdown_headings_split_sections():
    sections = split_markdown(MARKDOWN)

    assert [(s.index, s.title) for s in sections] == [(0, ""), (1, "Handbook"), (2, "Payroll")]
    assert sections[0].text.startswith("---\nrbic:") and sections[0].text.endswith("Preamble text.\n\n")
    assert sections[1].text.startswith("# Handbook\n") and "# not a heading" in sections[1].text
    assert sections[2].text.startswith("## Payroll ##\n") and "#hashtag" in sections[2].text
    assert "".join(s.text for s in sections) == MARKDOWN


def test_markdown_without_preamble_has_empty_section_zero():
    sections = split_markdown("# Title\nbody\n")
    assert sections == [Section(0, "", ""), Section(1, "Title", "# Title\nbody\n")]


def test_pdf_pages_are_sections_indexed_by_page():
    pages = [Document(page_content=f"page {n} text", metadata={"page": n}) for n in range(3)]
    sections = split_sections(pages, "report.pdf")
    assert [(s.index, s.title, s.text) for s in sections] == [
        (0, "page 1", "page 0 text"), (1, "page 2", "page 1 text"), (2, "page 3", "page 2 text"),
    ]


def test_text_and_images_are_one_section():
    document = Document(page_content="# not split\nfor txt\n# files", metadata={})
    assert split_sections([document], "notes.txt") == [Section(0, "", document.page_content)]
    assert split_sections([document], "scan.PNG") == [Section(0, "", document.page_content)]
    assert [s.title for s in split_sections([document], "notes.md")] == ["", "not split", "files"]
