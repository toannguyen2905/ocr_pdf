"""Xóa text bằng PyMuPDF, sau đó dùng page.get_drawings() để lấy bản vẽ (vector)
và vẽ bbox của từng bản vẽ lên PDF.

Input khai báo trực tiếp bằng biến trong main(), không dùng tham số dòng lệnh.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf


def remove_all_text(input_pdf: Path, output_pdf: Path) -> None:
    """Xóa toàn bộ text, giữ nguyên ảnh và đường vector."""
    if input_pdf.resolve() == output_pdf.resolve():
        raise ValueError("File đầu vào và file đầu ra phải khác nhau.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(input_pdf) as doc:
        for page in doc:
            page.add_redact_annot(page.rect, fill=False, cross_out=False)
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_NONE,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                text=pymupdf.PDF_REDACT_TEXT_REMOVE,
            )
        doc.save(output_pdf, garbage=4, clean=True, deflate=True)

    print(f"Đã tạo PDF không có text: {output_pdf}")


def draw_drawing_bboxes(pdf_path: Path, output_pdf: Path, page_number: int) -> None:
    """Lấy bản vẽ bằng page.get_drawings() trên 1 trang, vẽ bbox lên PDF."""
    if pdf_path.resolve() == output_pdf.resolve():
        raise ValueError("PDF nguồn và PDF output phải khác nhau.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(pdf_path) as doc:
        page = doc[page_number - 1]
        drawings = page.get_drawings()
        print(f"Trang {page_number}: tìm thấy {len(drawings)} bản vẽ")

        for i, drawing in enumerate(drawings):
            rect = drawing["rect"]
            page.draw_rect(rect, color=(1, 0, 0), width=1, overlay=True)
            page.insert_text(
                pymupdf.Point(rect.x0, max(rect.y0 - 2, 0)),
                str(i),
                fontsize=5,
                color=(0, 0, 1),
                overlay=True,
            )

        doc.save(output_pdf, garbage=4, clean=True, deflate=True)

    print(f"Đã tạo PDF có bbox bản vẽ: {output_pdf}")


def main() -> None:
    input_pdf = Path(
        "/home/nbc/dev_object_detect/pdf_test/4LFJ4402.pdf"
    )
    page_number = 1

    no_text_pdf = input_pdf.with_name(f"{input_pdf.stem}_no_text.pdf")
    output_pdf = input_pdf.with_name(f"{input_pdf.stem}_no_text_drawings_marked.pdf")

    remove_all_text(input_pdf, no_text_pdf)
    draw_drawing_bboxes(no_text_pdf, output_pdf, page_number)


if __name__ == "__main__":
    main()
