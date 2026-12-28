import json

import pytest
from PIL import Image
from conftest import FakeEmbedder, write_rules

from kb import loaders
from kb.pipeline import COLLECTION_NAME, doc_id_for, open_client, run_ingest


@pytest.fixture
def folder(tmp_path, policy_dir):
    write_rules(policy_dir, [
        {"match": "**", "sensitivity": "internal", "topics": ["general"], "allowed_groups": ["all"]},
    ])
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


@pytest.fixture
def ocr_works(monkeypatch):
    monkeypatch.setattr(loaders, "ocr_status", lambda: None)
    monkeypatch.setattr(loaders.pytesseract, "image_to_string", lambda image, config="": "Scanned lyrics line")


@pytest.fixture
def ocr_missing(monkeypatch):
    monkeypatch.setattr(loaders, "ocr_status", lambda: "Tesseract is not installed")


def scanned_pdf(path):
    Image.new("RGB", (200, 100), "white").save(path, "PDF")
    return path


def ingest(tmp_path, folder, policy_dir):
    report = run_ingest(
        [folder], embedder=FakeEmbedder(), chroma_path=tmp_path / "chroma",
        policy_dir=policy_dir, quarantine_path=tmp_path / "quarantine.jsonl",
        review_queue_path=tmp_path / "review_queue.jsonl",
    )
    collection = open_client(tmp_path / "chroma").get_collection(COLLECTION_NAME)
    quarantine = [json.loads(line) for line in (tmp_path / "quarantine.jsonl").read_text().splitlines()]
    return report, collection, quarantine


def test_image_only_pdf_page_is_ocrd(tmp_path, folder, policy_dir, ocr_works):
    pdf = scanned_pdf(folder / "scan.pdf")

    report, collection, quarantine = ingest(tmp_path, folder, policy_dir)

    stored = collection.get(where={"doc_id": doc_id_for(pdf)}, include=["documents", "metadatas"])
    assert report.indexed == 1 and quarantine == []
    assert stored["documents"] == ["Scanned lyrics line"]
    assert stored["metadatas"][0]["sensitivity"] == "internal"


def test_pdf_pages_are_sections_with_page_chunk_ids(tmp_path, folder, policy_dir, ocr_works):
    pdf = folder / "two.pdf"
    pages = [Image.new("RGB", (200, 100), "white") for _ in range(2)]
    pages[0].save(pdf, "PDF", save_all=True, append_images=pages[1:])

    _, collection, _ = ingest(tmp_path, folder, policy_dir)

    stored = collection.get(where={"doc_id": doc_id_for(pdf)}, include=["metadatas"])
    doc_id = doc_id_for(pdf)
    assert sorted(stored["ids"]) == [f"{doc_id}:0:0", f"{doc_id}:1:0"]
    assert sorted((m["section"], m["section_title"]) for m in stored["metadatas"]) == [(0, "page 1"), (1, "page 2")]


def test_image_only_pdf_is_quarantined_without_ocr(tmp_path, folder, policy_dir, ocr_missing):
    pdf = scanned_pdf(folder / "scan.pdf")

    report, collection, quarantine = ingest(tmp_path, folder, policy_dir)

    assert report.quarantined == 1
    assert collection.get(where={"doc_id": doc_id_for(pdf)})["ids"] == []
    assert "Tesseract is not installed" in quarantine[0]["reason"]


def test_image_file_is_quarantined_not_skipped_without_ocr(tmp_path, folder, policy_dir, ocr_missing):
    Image.new("RGB", (50, 50), "white").save(folder / "photo.png")

    report, _, quarantine = ingest(tmp_path, folder, policy_dir)

    assert report.quarantined == 1
    assert quarantine[0]["path"].endswith("photo.png")


def test_image_file_is_ocrd(tmp_path, folder, policy_dir, ocr_works):
    image = folder / "photo.png"
    Image.new("RGB", (50, 50), "white").save(image)

    _, collection, _ = ingest(tmp_path, folder, policy_dir)

    assert collection.get(where={"doc_id": doc_id_for(image)}, include=["documents"])["documents"] == ["Scanned lyrics line"]


def page(blocks, size=(1000, 1000)):
    image = Image.new("L", size, 255)
    for box in blocks:
        image.paste(0, box)
    return image


def test_gutter_found_between_two_columns():
    gutter = loaders.find_gutter(page([(50, 100, 380, 900), (560, 100, 950, 900)]))
    assert 380 < gutter < 560


def test_gutter_tolerates_full_width_footer():
    footer = (50, 960, 950, 975)
    assert loaders.find_gutter(page([(50, 100, 380, 900), (560, 100, 950, 900), footer])) is not None


def test_no_gutter_for_single_column():
    assert loaders.find_gutter(page([(50, 100, 950, 900)])) is None


def test_no_gutter_for_blank_or_left_only_page():
    assert loaders.find_gutter(page([])) is None
    assert loaders.find_gutter(page([(50, 100, 250, 900)])) is None


def test_no_gutter_for_narrow_gap():
    assert loaders.find_gutter(page([(50, 100, 495, 900), (505, 100, 950, 900)])) is None


def test_two_column_page_is_read_column_by_column(ocr_works, monkeypatch):
    calls = []
    monkeypatch.setattr(loaders.pytesseract, "image_to_string",
                        lambda image, config="": calls.append((image.width, config)) or f"col{len(calls)}")
    text = loaders.ocr_page_image(page([(50, 100, 380, 900), (560, 100, 950, 900)]).convert("RGBA"))
    assert text == "col1\n\ncol2"
    assert [config for _, config in calls] == ["--psm 4", "--psm 4"]
    assert sum(width for width, _ in calls) == 2000


@pytest.mark.parametrize("raw, cleaned", [
    ("| still believe", "I still believe"),
    ("God, | believe", "God, I believe"),
    ("|'m here and |’ll stay", "I'm here and I’ll stay"),
    ("Name | Salary", "Name | Salary"),
    ("4///|5///|1/3///", "4///|5///|1/3///"),
    ("a || b", "a || b"),
])
def test_clean_ocr_text(raw, cleaned):
    assert loaders.clean_ocr_text(raw) == cleaned
