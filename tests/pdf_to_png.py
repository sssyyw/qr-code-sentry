from pathlib import Path

import pypdfium2 as pdfium


def first_page_png(pdf_path: Path, out: Path, dpi: int = 150) -> Path:
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        pdf[0].render(scale=dpi / 72).to_pil().save(out)
    finally:
        pdf.close()
    return out
