import re
from dataclasses import dataclass
from pathlib import Path

from kb.label_sources import FRONT_MATTER

HEADING = re.compile(r"#{1,6}\s+(.*?)(?:\s+#+)?\s*\Z", re.DOTALL)
FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")


@dataclass(frozen=True)
class Section:
    index: int
    title: str
    text: str


def split_markdown(text):
    front_matter = FRONT_MATTER.match(text)
    preamble = front_matter.group(0) if front_matter else ""
    sections = [["", [preamble]]]
    fence = None
    for line in text[len(preamble):].splitlines(keepends=True):
        opening = FENCE.match(line)
        if fence is None and opening:
            fence = opening.group(1)
        elif fence is not None and opening and opening.group(1)[0] == fence[0] and len(opening.group(1)) >= len(fence):
            fence = None
        elif fence is None and (heading := HEADING.match(line.rstrip("\r\n"))):
            sections.append([heading.group(1).strip(), []])
        sections[-1][1].append(line)
    return [Section(index, title, "".join(lines)) for index, (title, lines) in enumerate(sections)]


def split_sections(documents, path):
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        sections = []
        for document in documents:
            page = int(document.metadata.get("page", 0))
            sections.append(Section(page, f"page {page + 1}", document.page_content))
        return sections
    text = "\n".join(document.page_content for document in documents)
    if suffix == ".md":
        return split_markdown(text)
    return [Section(0, "", text)]
