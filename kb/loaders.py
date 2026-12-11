import os
import re
import shutil
from functools import lru_cache
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from pypdf import PdfReader

try:
    import pytesseract
    from PIL import Image
except ImportError:
    pytesseract = None

PDF_SUFFIXES = {".pdf"}
TEXT_SUFFIXES = {".txt", ".md"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
GUTTER_MAX_DARK = 0.03
GUTTER_MIN_WIDTH = 0.02
UPSCALE_BELOW_WIDTH = 1600
# Tesseract often reads a capital I as "|". Only a lone "|" followed by a lowercase
# word or an I-contraction is replaced, so table separators like "Name | Salary" stay.
MISREAD_I = re.compile(r"(?<!\S)\|(?=\s[a-z]|['’](?:m|ll|ve|d)\b)")


class OCRUnavailable(Exception):
    pass


@lru_cache(maxsize=1)
def ocr_status():
    """Return None when OCR works, otherwise the reason it does not."""
    if pytesseract is None:
        return "pytesseract and pillow are not installed"
    command = os.environ.get("TESSERACT_CMD")
    if not command and not shutil.which("tesseract") and WINDOWS_TESSERACT.exists():
        command = str(WINDOWS_TESSERACT)
    if command:
        pytesseract.pytesseract.tesseract_cmd = command
    try:
        pytesseract.get_tesseract_version()
    except (pytesseract.TesseractNotFoundError, OSError):
        return "Tesseract is not installed or not on PATH (set TESSERACT_CMD)"
    return None


def require_ocr():
    reason = ocr_status()
    if reason:
        raise OCRUnavailable(reason)


def ocr_image(image, config=""):
    require_ocr()
    return pytesseract.image_to_string(image, config=config)


def to_grayscale(image):
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image)
    return image.convert("L")


def find_gutter(gray):
    """Return the x of a vertical blank gap between two text columns, or None.

    The gap must lie in the middle 30-70% of the page, be at least 2% of the
    page wide, and have text on both sides. A full-width header or footer is
    tolerated: a pixel column counts as blank when under 3% of it is dark.
    """
    width, height = gray.size
    dark = gray.point(lambda p: 1 if p < 128 else 0).tobytes()
    counts = [sum(dark[x::width]) for x in range(width)]
    limit = GUTTER_MAX_DARK * height
    best_start, best_width, run_start = 0, 0, None
    for x in range(int(width * 0.3), int(width * 0.7) + 1):
        if counts[x] <= limit:
            run_start = x if run_start is None else run_start
            if x - run_start + 1 > best_width:
                best_start, best_width = run_start, x - run_start + 1
        else:
            run_start = None
    if best_width < GUTTER_MIN_WIDTH * width:
        return None
    if not any(counts[:best_start]) or not any(counts[best_start + best_width:]):
        return None
    return best_start + best_width // 2


def clean_ocr_text(text):
    return MISREAD_I.sub("I", text)


def ocr_page_image(image):
    """OCR one page image: split two-column layouts, upscale small scans, fix common misreads."""
    require_ocr()
    gray = to_grayscale(image)
    gutter = find_gutter(gray)
    width, height = gray.size
    scale = 2 if width < UPSCALE_BELOW_WIDTH else 1
    if gutter is None:
        boxes, config = [(0, 0, width, height)], ""
    else:
        boxes, config = [(0, 0, gutter, height), (gutter, 0, width, height)], "--psm 4"
    texts = []
    for box in boxes:
        column = gray.crop(box)
        if scale > 1:
            column = column.resize((column.width * scale, column.height * scale), Image.LANCZOS)
        texts.append(ocr_image(column, config).strip())
    return clean_ocr_text("\n\n".join(t for t in texts if t))


def iter_files(folder):
    suffixes = PDF_SUFFIXES | TEXT_SUFFIXES | IMAGE_SUFFIXES
    return sorted(
        path for path in Path(folder).rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    )


def load_pdf(path):
    """Load a PDF page by page; pages without a text layer are OCR'd from their embedded images."""
    pages = PyPDFLoader(str(path)).load()
    reader = None
    for page in pages:
        if page.page_content.strip():
            continue
        reader = reader or PdfReader(str(path))
        number = page.metadata.get("page", 0)
        texts = [ocr_page_image(image.image) for image in reader.pages[number].images]
        page.page_content = "\n".join(t.strip() for t in texts if t.strip())
        page.metadata["ocr"] = True
    return pages


def load_file(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        return load_pdf(path)
    if suffix in TEXT_SUFFIXES:
        return TextLoader(str(path), encoding="utf-8").load()
    if suffix in IMAGE_SUFFIXES:
        require_ocr()
        with Image.open(path) as image:
            text = ocr_page_image(image)
        return [Document(page_content=text, metadata={"source": str(path), "ocr": True})]
    raise ValueError(f"unsupported file type: {path.suffix}")
